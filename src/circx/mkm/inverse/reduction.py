"""Incremental chemical partitions for a fixed Gaussian inverse experiment."""

from dataclasses import dataclass, fields
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from ...measurements import _positive, _real
from ...uncertainty import physical_uncertainty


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


@dataclass(frozen=True)
class ReductionTrial:
    pssh_species: tuple
    equilibrium_reactions: tuple
    added: tuple
    fits: tuple[PartitionFit, ...]
    changes: dict
    failures: tuple
    refit_attempted: bool


@dataclass(frozen=True)
class ReductionResult:
    """Only the final accepted partition is returned for subsequent replay."""

    pssh_species: tuple
    equilibrium_reactions: tuple
    grids: tuple
    refinement: dict
    reference: tuple[PartitionFit, ...]
    trials: tuple[ReductionTrial, ...]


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
    def __init__(self, predict, data, targets, score_tol, rcond, maxiter, limits):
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
        return y, C, extent, validation, _information(J, C, G)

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
        if len(free):
            result = minimize(
                lambda a: terms(tuple(a))[:2],
                x,
                method="trust-exact",
                jac=True,
                hess=lambda a: terms(tuple(a))[2],
                options={"gtol": self.tol, "maxiter": self.maxiter},
            )
            x = result.x
        f, g, H, q = terms(tuple(x))
        # Near a minimum the predicted decrease can round away before the
        # score passes. Allow one verified correction within the same budget.
        if (
            len(free)
            and result.nit < self.maxiter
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
                f"nonstationary or nonpositive fit curvature at iteration {result.nit}, max score {np.max(abs(g)):.6g}, decrement {decrement:.6g}"
            )
        self.evaluate(q)
        return q, f, g, H

    def fit(self, start, profiles, anchors=None):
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
        inv = np.linalg.inv(H)
        if anchors is None:
            anchors = np.array(
                [[q[i] + s * 1.95996398454 * np.sqrt(inv[i, i]) for s in (-1, 1)] for i in profiles]
            )
        penalties = []
        for i, pair in zip(profiles, anchors, strict=True):
            for anchor in pair:
                initial = q + (anchor - q[i]) * inv[:, i] / inv[i, i]
                _, v, _, _ = self.optimize(initial, (i, anchor))
                if v < f - self.tol:
                    raise ValueError("conditional fit improved optimum")
                penalties.append(2 * (v - f))
        return PartitionFit(
            q, t, *cov, f, float(np.max(abs(g))), _decrement(H, g), anchors, np.array(penalties)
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
):
    """Greedily test joint QE and PSSH partitions against the original MLE.

    build(grid, species, reactions) returns a JAX function of the scaled
    parameter vector yielding PartitionPrediction. Provide coarser grids
    followed by a fine (cells, steps) pair, varying one resolution at a time.
    Profiles are fit-coordinate indices. Offsets are optional extra vectors
    relative to the finite optimum. Targets maps fit coordinates to physical
    quantities. The search runs on the host, with fixed-grid JIT kernels.
    With screen=False, attempt refits even after preliminary budget violations
    for timing comparisons. The same acceptance limits always apply.
    """
    if type(screen) is not bool:
        raise ValueError("screen must be a boolean")
    obs = _real(data, "data")
    start = _real(initial, "initial")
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
    if not options:
        raise ValueError("no candidate indices")
    transform = jax.jit(lambda q: (targets(q), jax.jacfwd(targets)(q)))

    def models(s, r):
        return tuple(
            _Model(build(g, s, r), obs, transform, score_tol, rcond, maxiter, limits) for g in grids
        )

    def failures(changes):
        return tuple(k for k, v in changes.items() if v > getattr(limits, k))

    full = models((), ())
    fine = full[-1].fit(start, profiles)
    base = tuple(m.fit(start, profiles, fine.anchors) for m in full[:-1]) + (fine,)
    refinement = _across_grids(full, base, full[-1], fine, rcond, offsets)
    failed = failures(refinement)
    if failed:
        raise ValueError(f"finite reference failed refinement {failed}")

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
            try:
                trial = models(s, r)
                for a, b, f, p in zip(full, trial, base, current, strict=True):
                    points = [f.parameters] + [f.parameters + d for d in offsets]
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
                    # Keep the total shift within the same budget. Two individually
                    # acceptable shifts can add in the same direction.
                    combined = _across_grids(trial, fits, full[-1], fine, rcond, offsets)
                    drift = _across_grids(trial, fits, trial[-1], fits[-1], rcond, offsets)
                    failed = failures(changes) + tuple("grid_" + k for k in failures(drift))
                    failed += tuple("combined_" + k for k in failures(combined) if k not in failed)
                    changes.update({"combined_" + k: v for k, v in combined.items()})
                    changes.update({"grid_" + k: v for k, v in drift.items()})
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as exc:
                failed = (str(exc) or type(exc).__name__,)
            history.append(ReductionTrial(s, r, option, fits, changes, failed, attempted))
            if not failed:
                species, reactions, current = s, r, fits
                options.remove(option)
                break
        else:
            break
    return ReductionResult(species, reactions, grids, refinement, base, tuple(history))
