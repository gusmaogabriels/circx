"""Incremental chemical partitions for a fixed Gaussian inverse experiment."""

from copy import copy
from dataclasses import dataclass, fields
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from ...measurements import _positive, _real
from ...uncertainty import physical_uncertainty
from . import _compiled
from .discovery import KineticDiscovery, Nomination


class PartitionPrediction(NamedTuple):
    """Independent rows of channel means, shared channel covariance and checks."""

    readings: object
    covariance: object
    extents: object
    validation: object
    success: object


@dataclass(frozen=True)
class ReductionLimits:
    """Required budgets in sensitivity, observation, extent and fit units."""

    sensitivity: float
    readings: float
    extent: float
    target: float
    covariance: float
    likelihood: float
    profile: float
    validation: float
    noise: float | None = None

    def __post_init__(self):
        if self.noise is None:
            object.__setattr__(self, "noise", self.covariance)
        for f in fields(self):
            _positive(getattr(self, f.name), f.name)
        if self.sensitivity >= 1:
            raise ValueError("sensitivity budget must be smaller than one")


@dataclass(frozen=True)
class PartitionFit:
    parameters: np.ndarray
    targets: np.ndarray
    observed: np.ndarray
    expected: np.ndarray
    loss: float
    score: float
    decrement: float
    anchors: np.ndarray
    penalties: np.ndarray
    profile_points: tuple = ()


@dataclass(frozen=True)
class PrecisionBudget:
    """Per-target bounds in physical units, in the order returned by targets.

    Supply simultaneous half-widths including nuisance uncertainty, a bound on
    independent numerical error, and the common-parameter shift relative to
    the finite model. The refit shift is computed from the two fitted targets.
    """

    requested: object
    full_half: object
    reduced_half: object
    numerical: object
    common: object
    estimable: object
    calibrated: bool
    simultaneous: bool
    strict: bool = False


@dataclass(frozen=True)
class PrecisionCheck:
    remaining: tuple
    common: tuple
    refit: tuple
    rejected: tuple


def _precision(bounds, full, reduced):
    if not isinstance(bounds, PrecisionBudget):
        raise ValueError("precision requires a PrecisionBudget")
    if bounds.calibrated is not True or bounds.simultaneous is not True:
        raise ValueError("precision requires calibrated simultaneous bounds")
    if type(bounds.strict) is not bool:
        raise ValueError("precision strict must be a boolean")
    estimable = np.asarray(bounds.estimable)
    if estimable.shape != full.shape or estimable.dtype.kind != "b" or not estimable.all():
        raise ValueError("precision requires stable estimable targets")
    vectors = [
        np.asarray(x)
        for x in (
            bounds.requested,
            bounds.full_half,
            bounds.reduced_half,
            bounds.numerical,
            bounds.common,
            full,
            reduced,
        )
    ]
    if not full.size or any(
        x.shape != full.shape or x.dtype.kind not in "fiu" or not np.isfinite(x).all()
        for x in vectors
    ):
        raise ValueError("precision requires aligned finite target vectors")
    remaining, refit, rejected = [], [], []
    # These host checks run once per joint refit. Compare the supplied numbers
    # exactly so a rounded subtraction cannot admit a boundary violation.
    for i, row in enumerate(zip(*vectors, strict=True)):
        w, a, b, n, c, x, y = (
            Fraction(*v.as_integer_ratio()) if v.dtype.kind == "f" else Fraction(int(v))
            for v in row
        )
        if min(w, a, b) <= 0 or n < 0:
            raise ValueError("precision requires positive widths and nonnegative numerical error")
        room = w - max(a, b) - n
        shift = max(abs(c), abs(y - x))
        if room <= 0 or shift > room or (bounds.strict and shift == room):
            rejected.append(i)
        remaining.append(float(room))
        refit.append(float(y - x))
    return PrecisionCheck(
        tuple(remaining), tuple(map(float, vectors[4])), tuple(refit), tuple(rejected)
    )


@dataclass(frozen=True)
class ReductionTrial:
    pssh_species: tuple
    equilibrium_reactions: tuple
    added: tuple
    fits: tuple[PartitionFit, ...]
    changes: dict
    failures: tuple
    refit_attempted: bool
    rechecked: tuple[Nomination, ...] = ()
    precision: PrecisionCheck | None = None


@dataclass(frozen=True)
class ReductionResult:
    """Only the final accepted partition is returned for subsequent replay."""

    pssh_species: tuple
    equilibrium_reactions: tuple
    grids: tuple
    refinement: dict
    reference: tuple[PartitionFit, ...]
    trials: tuple[ReductionTrial, ...]
    nominations: tuple[Nomination, ...] = ()


def _information(J, C, G):
    """Factor of the expected Gaussian information, including noise parameters."""
    W = np.linalg.solve(np.linalg.cholesky(C), np.eye(len(C)))
    A = np.einsum("ab,nbk->nak", W, J)
    B = np.einsum("ab,bck,dc->adk", W, G, W)
    return np.vstack((A.reshape(-1, J.shape[-1]), np.sqrt(len(J) / 2) * B.reshape(-1, J.shape[-1])))


def _relative(A, B, rcond):
    _, s, v = np.linalg.svd(A, full_matrices=False)
    if len(s) < A.shape[1] or s[-1] <= s[0] * rcond:
        raise ValueError("unresolved reference direction")
    return np.linalg.norm((B - A) @ (v.T / s), 2)


def _decrement(H, g):
    """Remaining Newton displacement in local standard errors."""
    if not len(g):
        return 0.0
    try:
        return float(np.linalg.norm(np.linalg.solve(np.linalg.cholesky(H), g)))
    except np.linalg.LinAlgError:
        return np.inf


class _Model:
    def __init__(
        self,
        predict,
        data,
        targets,
        score_tol,
        rcond,
        maxiter,
        limits,
        compiled=False,
        hybrid=False,
    ):
        self.data = data
        self.shape = data.shape
        self.tol, self.cut, self.maxiter = score_tol, rcond, maxiter
        self.targets = targets
        self.loss_budget = min(limits.profile, limits.likelihood)

        def sample(q):
            p = predict(q)
            return (p.readings, p.covariance), p

        def loss(q, obs):
            p = predict(q)
            L = jnp.linalg.cholesky(p.covariance)
            z = jax.scipy.linalg.solve_triangular(L, (p.readings - obs).T, lower=True)
            nll = 0.5 * jnp.sum(z * z) + len(obs) * jnp.log(jnp.diag(L)).sum()
            nll += 0.5 * obs.size * jnp.log(2 * jnp.pi)
            value = jnp.where(p.success, nll, jnp.nan)
            return value, value

        def gradient(q, obs):
            g, value = jax.jacfwd(loss, has_aux=True)(q, obs)
            return g, (value, g)

        self.sample = jax.jit(jax.jacfwd(sample, has_aux=True))
        self.terms = jax.jit(jax.jacfwd(gradient, has_aux=True))

        if hybrid:
            from .hybrid import _hybrid

            self.newton = _hybrid(gradient, self.terms)
        else:
            self.newton = _compiled.newton(self.terms) if compiled else None

    def evaluate(self, q):
        (J, G), pred = jax.device_get(self.sample(q))
        y, C, extent, validation, success = map(np.asarray, pred)
        if (
            success.shape
            or success.dtype.kind != "b"
            or not success
            or any(
                a.dtype != np.float64 or not np.isfinite(a).all()
                for a in (y, C, extent, validation, J, G)
            )
        ):
            raise ValueError(
                "invalid simulation or derivatives, require successful float64 predictions"
            )
        m = self.shape[1]
        if (
            y.shape != self.shape
            or C.shape != (m, m)
            or not extent.size
            or validation.ndim != 2
            or validation.shape[1] != m
            or not len(validation)
            or not np.allclose(C, C.T, rtol=1e-12, atol=0)
            or not np.allclose(G, G.swapaxes(0, 1), rtol=1e-12, atol=1e-14)
        ):
            raise ValueError("inconsistent observation or covariance dimensions")
        # Match the symmetric part used by JAX Cholesky in the likelihood.
        C = (C + C.T) / 2
        G = (G + G.swapaxes(0, 1)) / 2
        factor = (
            _information(J, C, G)
            if self.newton is None
            else np.asarray(_compiled.information(J, C, G))
        )
        if not np.isfinite(factor).all():
            raise ValueError("invalid information factor")
        return y, C, extent, validation, factor

    def optimize(self, start, fixed=None):
        free = np.arange(len(start))
        if fixed is not None:
            free = free[free != fixed[0]]

        @lru_cache(maxsize=1)
        def terms(key):
            q = start.copy()
            q[free] = key
            if fixed is not None:
                q[fixed[0]] = fixed[1]
            H, (f, g) = jax.device_get(self.terms(q, self.data))
            if not all(np.isfinite(a).all() for a in (f, g, H)):
                raise ValueError("invalid likelihood or derivatives")
            return float(f), g[free], H[np.ix_(free, free)], q

        x = start[free]
        iterations = 0
        if self.newton is not None:
            mask = np.zeros(len(start), dtype=bool)
            mask[free] = True
            initial = start.copy()
            if fixed is not None:
                initial[fixed[0]] = fixed[1]
            iterations, q, f, g, H = jax.device_get(
                self.newton(initial, self.data, mask, self.tol, self.maxiter)
            )
            if not np.isfinite(f):
                raise ValueError("nonstationary fit, invalid likelihood or nonpositive curvature")
            f, g, H = float(f), g[free], H[np.ix_(free, free)]
        elif len(free):
            result = minimize(
                lambda a: terms(tuple(a))[:2],
                x,
                method="trust-exact",
                jac=True,
                hess=lambda a: terms(tuple(a))[2],
                options={"gtol": self.tol, "maxiter": self.maxiter},
            )
            iterations, x = result.nit, result.x
        if self.newton is None:
            f, g, H, q = terms(tuple(x))
        # Near a minimum the predicted decrease can round away before the
        # score passes. Allow one verified correction within the same budget.
        if (
            self.newton is None
            and len(free)
            and iterations < self.maxiter
            and np.max(abs(g)) > self.tol
            and np.linalg.eigvalsh(H)[0] > 0
        ):
            delta = np.linalg.solve(H, g)
            roundoff = 64 * np.finfo(float).eps * max(1.0, abs(f))
            if g @ delta <= roundoff:
                trial = terms(tuple(x - delta))
                if trial[0] <= f + roundoff and np.max(abs(trial[1])) < np.max(abs(g)):
                    f, g, H, q = trial
        # A large common residual can erase the entire profile penalty
        # when subtracting two NLLs. Refuse to certify an unresolved contrast.
        if 64 * abs(np.spacing(f)) >= self.loss_budget:
            raise ValueError("insufficient precision for likelihood comparison")
        decrement = _decrement(H, g)
        if len(free) and (np.max(abs(g)) > self.tol or not decrement <= self.tol):
            raise ValueError(
                f"nonstationary or nonpositive fit curvature at iteration {iterations}, max score {np.max(abs(g)):.6g}, decrement {decrement:.6g}"
            )
        if fixed is not None:
            self.evaluate(q)
        return q, f, g, H

    def fit(self, start, profiles, anchors=None, *, interior=False):
        q, f, g, H = self.optimize(start)
        A = self.evaluate(q)[-1]
        t, D = map(np.asarray, self.targets(q))
        if t.ndim != 1 or not np.isfinite(t).all():
            raise ValueError("targets must be a finite vector")
        cov = []
        for matrix, method in [(H, "observed"), (A, "whitened_jacobian")]:
            u = physical_uncertainty(
                matrix, D, score=g, score_tol=self.tol, method=method, rcond=self.cut
            )
            if not u.stable.all() or min(u.ranks) < len(q):
                raise ValueError("unresolved target or unstable rank")
            cov.append(u.covariance)
        if self.newton is not None:
            check = jax.device_get(_compiled.target_covariance(H, A, D))
            for direct, verified in zip(check, cov, strict=True):
                scale = np.sqrt(np.diag(verified))
                if not np.isfinite(direct).all() or np.any(
                    abs(direct - verified) > 1e-7 * np.outer(scale, scale)
                ):
                    raise ValueError("inconsistent compiled target covariance")
        inv = np.linalg.inv(H)
        if anchors is None:
            c = 1.95996398454
            levels = (-c, -1.0, 1.0, c) if interior else (-c, c)
            anchors = np.array([[q[i] + s * np.sqrt(inv[i, i]) for s in levels] for i in profiles])
        penalties, points = [], []
        for i, pair in zip(profiles, anchors, strict=True):
            for anchor in pair:
                initial = q + (anchor - q[i]) * inv[:, i] / inv[i, i]
                point, v, _, _ = self.optimize(initial, (i, anchor))
                points.append(point)
                if v < f - self.tol:
                    raise ValueError("conditional fit improved optimum")
                penalties.append(2 * (v - f))
        return PartitionFit(
            q,
            t,
            *cov,
            f,
            float(np.max(abs(g))),
            _decrement(H, g),
            anchors,
            np.array(penalties),
            tuple(points),
        )


def _compare(changes, items):
    for key, value in items.items():
        v = float(np.max(abs(value)))
        if not np.isfinite(v):
            raise ValueError("nonfinite comparison")
        changes[key] = max(v, changes.get(key, 0.0))


def _signals(changes, a, b, rcond):
    y, C, e, z, A = a
    u, C_trial, d, w, B = b
    if any(i.shape != j.shape for i, j in zip(a, b, strict=True)):
        raise ValueError("changed observation or extent shape")
    L = np.linalg.cholesky(C)

    # Test changes in channel noise even in directions where the predicted
    # means and the fitted target uncertainty happen to agree.
    left = np.linalg.solve(L, C_trial - C)
    noise = np.linalg.norm(np.linalg.solve(L, left.T), 2)

    def distance(x):
        return np.linalg.norm(np.linalg.solve(L, x.T), axis=0)

    _compare(
        changes,
        dict(
            noise=noise,
            readings=distance(y - u),
            validation=distance(z - w),
            extent=e - d,
            sensitivity=_relative(A, B, rcond),
        ),
    )


def _inference(changes, a, b):
    def error(x, y):
        sd = np.sqrt(np.diag(x))
        return np.max(abs(x - y) / np.outer(sd, sd))

    _compare(
        changes,
        dict(
            target=(a.targets - b.targets) / np.sqrt(np.diag(a.observed)),
            covariance=max(error(a.observed, b.observed), error(a.expected, b.expected)),
        ),
    )
    if not np.array_equal(a.anchors, b.anchors):
        raise ValueError("profile anchors must match")
    _compare(changes, dict(profile=a.penalties - b.penalties, likelihood=2 * abs(a.loss - b.loss)))


def _across_grids(models, fits, reference, fine, cut, offsets):
    changes = {}
    q = fine.parameters
    points = [(x, reference.evaluate(x)) for x in (q, *(q + d for d in offsets))]
    for m, f in zip(models[:-1], fits[:-1], strict=True):
        for x, signals in points:
            _signals(changes, signals, m.evaluate(x), cut)
        _signals(changes, points[0][1], m.evaluate(f.parameters), cut)
        _inference(changes, fine, f)
    return changes


def fit_partitions(
    build,
    data,
    initial,
    targets,
    *,
    grids,
    limits,
    profiles,
    pssh_species=(),
    equilibrium_reactions=(),
    offsets=(),
    rcond=1e-7,
    score_tol=1e-7,
    maxiter=100,
    screen=True,
    compiled=False,
    batch=False,
    precision=None,
    optimizer=None,
):
    """Greedily test joint QE and PSSH partitions against the original MLE.

    Pass KineticDiscovery or SpatialDiscovery for automatic proposals. Otherwise
    build(grid, species, reactions) returns a JAX function of the scaled
    parameter vector yielding PartitionPrediction. Provide coarser grids
    followed by a fine (cells, steps) pair, varying one resolution at a time.
    Profiles are fit-coordinate indices. Offsets are optional extra vectors
    relative to the finite optimum. Targets maps fit coordinates to physical
    quantities. The search runs on the host, with fixed-grid JIT kernels.
    With batch=True, data and initial have a leading experiment axis. Supply
    one immutable model, design, calibration and objective for the entire call.
    Fit results are independent, returned as a tuple. Compiled functions live
    only for this call. With compiled=True, use local positive-curvature Newton
    steps, JIT information checks and batched speed probes. Nonstationary
    solutions fail closed. The default optimizer is SciPy trust-exact.
    Set optimizer="hybrid" for a JAX Optax L-BFGS warm start followed by
    the same compiled Newton checks. It requires the hybrid optional extra.
    Optionally supply precision(data, reference, fits, species, reactions).
    It must return a PrecisionBudget for each joint proposal. Both fit tuples
    follow grids in order. Reference always denotes the original finite fits.
    With screen=False, attempt refits even after preliminary budget violations
    for timing comparisons. The same acceptance limits always apply.
    """
    if precision is not None and not callable(precision):
        raise ValueError("precision must be callable")
    if type(batch) is not bool or type(compiled) is not bool:
        raise ValueError("batch and compiled must be booleans")
    if type(screen) is not bool:
        raise ValueError("screen must be a boolean")
    if optimizer not in (None, "scipy", "newton", "hybrid"):
        raise ValueError("expected scipy, newton or hybrid optimizer")
    if compiled and optimizer == "scipy":
        raise ValueError("compiled=True requires a JAX optimizer")
    compiled = compiled or optimizer in ("newton", "hybrid")
    obs = _real(data, "data")
    start = _real(initial, "initial")
    if batch:
        if (
            obs.ndim != 3
            or start.ndim != 2
            or len(obs) != len(start)
            or not obs.size
            or not start.size
            or not np.isfinite(obs).all()
            or not np.isfinite(start).all()
        ):
            raise ValueError("supply aligned finite batches of observations and starts")
        datasets = tuple(zip(obs, start, strict=True))
        obs, start = datasets[0]
    else:
        datasets = ((obs, start),)
    if not jax.config.x64_enabled:
        raise ValueError("enable JAX x64 before fitting partitions")
    if (
        obs.ndim != 2
        or not obs.size
        or start.ndim != 1
        or not start.size
        or not np.isfinite(obs).all()
        or not np.isfinite(start).all()
    ):
        raise ValueError("expected finite observation matrix and parameter vector")
    if (
        not isinstance(limits, ReductionLimits)
        or type(maxiter) is not int
        or maxiter < 1
        or not 0 < _positive(rcond, "rcond") < 0.1
    ):
        raise ValueError("invalid limits, iterations or cutoff")
    score_tol = _positive(score_tol, "score_tol")
    grids = tuple(tuple(g) for g in grids)
    if not grids or any(len(g) != 2 or any(type(x) is not int or x < 1 for x in g) for g in grids):
        raise ValueError("expected positive grid pairs")
    nx, nt = grids[-1]
    axes = set()
    for i, j in grids[:-1]:
        if i == nx and j < nt:
            axes.add("time")
        elif j == nt and i < nx:
            axes.add("space")
        else:
            raise ValueError("vary one grid axis at a time")
    if "time" not in axes or (nx > 1 and "space" not in axes):
        raise ValueError("missing independent refinement grids")

    def indices(seq):
        seq = tuple(seq)
        if any(type(i) is not int or i < 0 for i in seq) or len(set(seq)) != len(seq):
            raise ValueError("expected distinct nonnegative indices")
        return seq

    profiles = indices(profiles)
    if not profiles or max(profiles) >= len(start):
        raise ValueError("supply at least one valid profile index")
    offsets = tuple(_real(x, "offset") for x in offsets)
    if any(x.shape != start.shape or not np.isfinite(x).all() for x in offsets):
        raise ValueError("invalid parameter offset")
    options = [("PSSH", i) for i in indices(pssh_species)] + [
        ("QE", i) for i in indices(equilibrium_reactions)
    ]
    auto = isinstance(build, KineticDiscovery)
    if auto and options:
        raise ValueError("automatic discovery requires no manual nominations")
    if auto and nx != 1:
        from .discovery import SpatialDiscovery

        if not isinstance(build, SpatialDiscovery):
            raise ValueError("automatic discovery requires one cell unless using SpatialDiscovery")
    if not auto and not options:
        raise ValueError("no candidate indices")
    transform = jax.jit(lambda q: (targets(q), jax.jacfwd(targets)(q)))

    # This cache lives for one call only. No data, fit decisions or profiles are reused.
    @lru_cache(maxsize=None)
    def templates(s, r):
        return tuple(
            _Model(
                build(g, s, r),
                obs,
                transform,
                score_tol,
                rcond,
                maxiter,
                limits,
                compiled,
                optimizer == "hybrid",
            )
            for g in grids
        )

    kernels = ()
    if auto:
        kernels = tuple(build._kernels(g, batched=compiled) for g in grids)
        if any(not np.array_equal(k[0][[0, -1]], kernels[-1][0][[0, -1]]) for k in kernels):
            raise ValueError("automatic discovery requires a common time interval")

    def fit_once(data, initial):
        def models(s, r):
            result = tuple(copy(m) for m in templates(s, r))
            for model in result:
                model.data = data
            return result

        return _search(
            build,
            models,
            initial,
            options.copy(),
            grids,
            profiles,
            offsets,
            limits,
            rcond,
            screen,
            kernels,
            compiled,
            precision,
        )

    if batch:
        return tuple(fit_once(y, x) for y, x in datasets)
    return fit_once(obs, start)


def _search(
    build,
    models,
    start,
    options,
    grids,
    profiles,
    offsets,
    limits,
    rcond,
    screen,
    kernels,
    compiled,
    precision,
):
    auto = bool(kernels)

    def failures(changes):
        return tuple(k for k, v in changes.items() if v > getattr(limits, k))

    full = models((), ())
    fine = full[-1].fit(start, profiles, interior=auto)
    base = tuple(m.fit(start, profiles, fine.anchors) for m in full[:-1]) + (fine,)
    refinement = _across_grids(full, base, full[-1], fine, rcond, offsets)
    failed = failures(refinement)
    if failed:
        raise ValueError(f"finite reference failed refinement {failed}")

    nominations = ()
    if auto:
        nominations = build._nominate(kernels, base, offsets, full, limits, batched=compiled)
        options = [record.candidate for record in nominations if not record.failures]
    species, reactions, current = (), (), base
    history = []
    while options:
        # Reconsider rejected additions after a successful change of parent.
        for option in options:
            kind, i = option
            s = species + (i,) if kind == "PSSH" else species
            r = reactions + (i,) if kind == "QE" else reactions
            changes = {}
            attempted = False
            fits = ()
            rechecked = ()
            check = None
            try:
                trial = models(s, r)
                for a, b, f, p in zip(full, trial, base, current, strict=True):
                    points = [f.parameters] + [f.parameters + d for d in offsets]
                    if auto:
                        points.extend(f.profile_points)
                    if current is not base:
                        points.append(p.parameters)
                    for x in points:
                        _signals(changes, a.evaluate(x), b.evaluate(x), rcond)
                failed = failures(changes)
                if not failed or not screen:
                    attempted = True
                    fits = tuple(
                        m.fit(p.parameters, profiles, f.anchors)
                        for m, p, f in zip(trial, current, base, strict=True)
                    )
                    for a, b, f, t in zip(full, trial, base, fits, strict=True):
                        _inference(changes, f, t)
                        _signals(changes, a.evaluate(f.parameters), b.evaluate(t.parameters), rcond)
                        _signals(changes, a.evaluate(t.parameters), b.evaluate(t.parameters), rcond)
                        if auto:
                            for x in t.profile_points:
                                _signals(changes, a.evaluate(x), b.evaluate(x), rcond)
                    # Keep the total shift within the same budget. Two individually
                    # acceptable shifts can add in the same direction.
                    combined = _across_grids(trial, fits, full[-1], fine, rcond, offsets)
                    drift = _across_grids(trial, fits, trial[-1], fits[-1], rcond, offsets)
                    failed = failures(changes) + tuple("grid_" + k for k in failures(drift))
                    failed += tuple("combined_" + k for k in failures(combined) if k not in failed)
                    changes.update({"combined_" + k: v for k, v in combined.items()})
                    changes.update({"grid_" + k: v for k, v in drift.items()})
                    if auto and not failed:
                        # Recheck the finite mechanism at the updated joint fit.
                        chosen = {("PSSH", j) for j in s} | {("QE", j) for j in r}
                        records = build._nominate(
                            kernels, fits, offsets, full, limits, batched=compiled
                        )
                        rechecked = tuple(x for x in records if x.candidate in chosen)
                        failed = tuple(
                            f"refit {x.candidate} {reason}"
                            for x in rechecked
                            for reason in x.failures
                        )
                    if precision is not None:
                        bounds = precision(full[-1].data, base, fits, s, r)
                        check = _precision(bounds, fine.targets, fits[-1].targets)
                        failed += tuple(f"precision[{i}]" for i in check.rejected)
            except (
                ValueError,
                np.linalg.LinAlgError,
                FloatingPointError,
                RuntimeError,
                OverflowError,
            ) as exc:
                failed = (str(exc) or type(exc).__name__,)
            history.append(
                ReductionTrial(s, r, option, fits, changes, failed, attempted, rechecked, check)
            )
            if not failed:
                species, reactions, current = s, r, fits
                options.remove(option)
                break
        else:
            break
    return ReductionResult(species, reactions, grids, refinement, base, tuple(history), nominations)
