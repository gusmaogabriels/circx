"""Host diagnostics for calibrated observations on a fixed physical schedule."""

from dataclasses import dataclass
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from .core.integration.refinement import _refine, coordinates


def _real(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be real")
    return a.astype(float, copy=False)


def _positive(x, name):
    a = _real(x, name)
    if a.ndim or not np.isfinite(a) or a <= 0:
        raise ValueError(f"{name} must be a finite positive scalar")
    return float(a)


def exposure_weights(times, starts, widths):
    """Return rows mapping nodal signals to point samples or rectangular means.

    The piecewise linear interpolant is integrated exactly over each window.
    Zero width selects an instantaneous observation. No extrapolation or delay.
    Build outside JAX transformations, then use the constant matrix in the fit.
    """
    t = coordinates(times)
    a = np.atleast_1d(_real(starts, "starts"))
    w = np.broadcast_to(_real(widths, "widths"), a.shape)
    b = a + w
    if (
        a.ndim != 1
        or not len(a)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.any(w < 0)
        or np.any((w > 0) & (b <= a))
    ):
        raise ValueError("expected a nonempty vector of starts and resolvable nonnegative widths")
    # Permit a single rounding step in a sum such as 0.1 + 0.2.
    b = np.where((w > 0) & (a < t[-1]) & (b == np.nextafter(t[-1], np.inf)), t[-1], b)
    if a.min() < t[0] or b.max() > t[-1]:
        raise ValueError("exposures must fit inside the computed time range")
    out = np.zeros((len(a), len(t)))
    for row, left, right in zip(out, a, b):
        i = max(0, min(len(t) - 2, np.searchsorted(t, left, side="right") - 1))
        if left == right:
            f = (left - t[i]) / (t[i + 1] - t[i])
            row[i : i + 2] = (1 - f, f)
        else:
            end = np.searchsorted(t, right)
            x = t[i:end]
            dx = np.diff(t[i : end + 1])
            lo = np.maximum(x, left)
            hi = np.minimum(t[i + 1 : end + 1], right)
            fraction = (hi - lo) / (right - left)
            slope = ((lo - x) / dx + (hi - x) / dx) * 0.5
            row[i:end] += fraction * (1 - slope)
            row[i + 1 : end + 1] += fraction * slope
    return out


@dataclass(frozen=True)
class MeasurementChange:
    """Distance and optional local refit of the fine model to coarse predictions."""

    distance: float
    worst_reading: int
    marginal_max: float
    rank: int | None = None
    singular_values: np.ndarray | None = None
    parameter_shift: np.ndarray | None = None
    remaining_distance: float | None = None
    estimable: bool | None = None
    target_shift: float | None = None
    target_sd: float | None = None
    influence: np.ndarray | None = None


@jax.jit
def _scaled_norm(x):
    # Rescale before squaring so a 1e-200 signal does not become zero.
    peak = jnp.max(jnp.abs(x))
    return peak * jnp.linalg.norm(x / jnp.where(peak == 0, 1., peak))


def _norm(x):
    with jax.enable_x64():
        return float(_scaled_norm(x))


def _noise(sigma, covariance, n):
    if (sigma is None) == (covariance is None):
        raise ValueError("supply either sigma or covariance")
    if sigma is not None:
        sd = np.broadcast_to(_real(sigma, "sigma"), (n,))
        if not np.isfinite(sd).all() or np.any(sd <= 0):
            raise ValueError("each reading needs a finite positive standard deviation")
        return sd, lambda x: x / sd[:, None]
    c = _real(covariance, "covariance")
    if c.shape != (n, n) or not np.isfinite(c).all() or not np.allclose(c, c.T, rtol=1e-12, atol=0):
        raise ValueError("expected a finite symmetric covariance on the full record")
    with jax.enable_x64():
        lower = jnp.linalg.cholesky(c, symmetrize_input=False)
    if not np.isfinite(lower).all():
        raise ValueError("covariance must be positive definite")

    def whiten(x):
        with jax.enable_x64():
            return np.asarray(solve_triangular(lower, x, lower=True))

    return np.sqrt(c.diagonal()), whiten


def measurement_change(
    coarse,
    fine,
    *,
    sigma=None,
    covariance=None,
    jacobian=None,
    target_gradient=None,
    target_change=0.0,
    rcond=None,
):
    """Compare matched readings in a joint noise metric, with optional nuisance refit.

    Jacobian rows describe fine readings, columns describe scaled fit coordinates.
    target_change is fine minus coarse at fixed parameters in physical target units.
    The returned shift includes the linearized adjustment of the fine model to
    coarse synthetic data. A scalar target outside the retained row space has
    no finite local uncertainty from these readings alone.
    """
    a, b = _real(coarse, "coarse"), _real(fine, "fine")
    if (
        a.ndim != 1
        or not a.size
        or a.shape != b.shape
        or not (np.isfinite(a).all() and np.isfinite(b).all())
    ):
        raise ValueError("expected matching finite vectors of readings")
    sd, whiten = _noise(sigma, covariance, len(a))
    raw = _real(target_change, "target_change")
    if raw.ndim or not np.isfinite(raw) or (target_gradient is None and raw != 0):
        raise ValueError("target_change requires a finite scalar and a target gradient")
    err = a - b
    d = whiten(err[:, None])[:, 0]
    ratios = abs(err) / sd
    if not np.isfinite(d).all() or not np.isfinite(ratios).all():
        raise ValueError("reading difference exceeds numerical range")
    largest = int(np.argmax(ratios))
    common = (_norm(d), largest, float(ratios[largest]))
    if jacobian is None:
        if target_gradient is not None or rcond is not None:
            raise ValueError("supply the reading Jacobian for a refit")
        return MeasurementChange(*common)
    J = _real(jacobian, "jacobian")
    if J.ndim != 2 or J.shape[0] != len(a) or not J.shape[1] or not np.isfinite(J).all():
        raise ValueError("expected one finite Jacobian row per reading")
    A = whiten(J)
    if not np.isfinite(A).all():
        raise ValueError("whitened Jacobian exceeds numerical range")
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    eps = np.finfo(float).eps * max(A.shape)
    cut = eps if rcond is None else _positive(rcond, "rcond")
    if cut >= 1:
        raise ValueError("rcond must be smaller than one")
    if not np.isfinite(s).all():
        raise ValueError("sensitivity spectrum exceeds numerical range")
    rank = int(np.count_nonzero(s > s[0] * cut))
    v = vt[:rank]
    projection = u[:, :rank].T @ d
    shift = v.T @ (projection / s[:rank])
    residual = _norm(d - u[:, :rank] @ projection)
    details = (*common, rank, s, shift, float(residual))
    if not np.isfinite(shift).all() or not np.isfinite(residual):
        raise ValueError("linearized fit exceeds numerical range")
    if target_gradient is None:
        return MeasurementChange(*details)
    g = _real(target_gradient, "target_gradient")
    if g.shape != (A.shape[1],) or not np.isfinite(g).all():
        raise ValueError("expected one finite target derivative per parameter")
    scale = np.max(abs(g))
    unit = g / scale if scale else g
    if _norm(unit - v.T @ (v @ unit)) > 32 * eps * _norm(unit):
        return MeasurementChange(*details, False, None, np.inf)
    change = float(raw + g @ shift)
    influence = u[:, :rank] @ ((v @ g) / s[:rank])
    uncertainty = _norm(influence)
    if not np.isfinite(change) or not np.isfinite(uncertainty):
        raise ValueError("target exceeds numerical range")
    return MeasurementChange(*details, True, change, uncertainty, influence)


@dataclass(frozen=True)
class _Gap:
    reading: float
    target: float

    @property
    def score(self):
        return max(self.reading, self.target)


def _comparison(observe, budget, sigma, covariance, target, target_atol, noise_radius, rcond):
    budget = _positive(budget, "budget")
    if (target is None) != (target_atol is None) or (target is None and rcond is not None):
        raise ValueError("supply a target callback and target_atol together")
    if noise_radius is not None:
        if target is None:
            raise ValueError("noise_radius requires a target")
        noise_radius = _positive(noise_radius, "noise_radius")
    if target is not None:
        target_atol = _positive(target_atol, "target_atol")

    def measure(solution, idx):
        readings = _real(observe(solution, idx), "readings").copy()
        if readings.ndim != 1 or not readings.size:
            raise ValueError("expected a vector of readings")
        extra = () if target is None else target(solution, idx)
        data = (readings, *(_real(x, "target data").copy() for x in extra))
        if target is not None and (len(data) != 4 or data[2].ndim):
            raise ValueError("expected Jacobian, scalar target and gradient")
        return data if all(np.isfinite(x).all() for x in data) else None

    def compare(a, b):
        noise = dict(sigma=sigma, covariance=covariance)
        if target is None:
            return _Gap(measurement_change(a[0], b[0], **noise).distance / budget, 0.0)
        if a[1].shape != b[1].shape or a[3].shape != b[3].shape:
            raise ValueError("keep the fitted coordinates fixed during refinement")
        reports = []
        for x, y in ((a, b), (b, a)):
            report = measurement_change(
                x[0],
                y[0],
                jacobian=y[1],
                target_change=y[2] - x[2],
                target_gradient=y[3],
                rcond=rcond,
                **noise,
            )
            if not report.estimable:
                return _Gap(report.distance / budget, np.inf)
            reports.append(report)
        bound = max(abs(r.target_shift) for r in reports)
        if noise_radius is not None:
            bound += noise_radius * _norm(reports[0].influence - reports[1].influence)
        return _Gap(reports[0].distance / budget, float(bound / target_atol))

    return measure, compare


def refine_measurements(
    solve,
    observe,
    *,
    grid,
    budget,
    sigma=None,
    covariance=None,
    target=None,
    target_atol=None,
    noise_radius=None,
    rcond=None,
    max_refinements=8,
    consecutive=2,
):
    """Bisect until the record and optional refitted target stabilize.

    solve(nodes) returns a solution or None. observe(solution, original_indices)
    returns one vector on the fixed acquisition schedule. Optional
    target(solution, original_indices) returns (reading Jacobian, scalar target,
    target gradient). The joint distance must be <= budget. Check the target
    shift for both directions of refitting against target_atol. A target outside
    either local row space prevents acceptance. With noise_radius, also include
    the worst additional discrepancy for the same perturbation of that radius
    in whitened coordinates. See measurement_change for units.
    """
    measure, gap = _comparison(
        observe, budget, sigma, covariance, target, target_atol, noise_radius, rcond
    )

    def compare(a, b):
        return gap(a, b).score

    return _refine(solve, measure, compare, grid, max_refinements, consecutive)
