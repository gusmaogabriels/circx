"""Host-side projection of simultaneous Gaussian bands for nonlinear models."""

from copy import deepcopy
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext

import numpy as np


def _array(value):
    x = np.asarray(value)
    if x.dtype.kind not in "fiu" or not x.size or not np.isfinite(x).all():
        raise ValueError("require nonempty finite real values")
    # Never silently round an enclosure inward or enlarge a requested budget.
    if (x.dtype.kind == "f" and x.itemsize > 8) or (
        x.dtype.kind in "iu" and (np.any(x > 2**53) or np.any(x < -(2**53)))
    ):
        raise ValueError("require values representable in float64")
    x = x.astype(float, copy=True)
    x.setflags(write=False)
    return x


def _up(x):
    return np.nextafter(x, np.inf)


def _down(x):
    return np.nextafter(x, -np.inf)


def _critical(size, alpha):
    # P(|Z|>z) <= sqrt(2/pi) exp(-z²/2)/z. Round the conservative bound
    # up and alpha*z down. Search hundredths without forming 1 - alpha.
    with localcontext(Context(prec=50)):
        lo, hi = 0, 5001
        while hi - lo > 1:
            i = (lo + hi) // 2
            z = Decimal(i) / 100
            if ((-z * z / 2).exp().next_plus() * (8 * size)).next_plus() < (
                Decimal.from_float(alpha) * (10 * z)
            ).next_minus():
                hi = i
            else:
                lo = i
    if hi > 5000:
        raise ValueError("unresolved Gaussian tail probability")
    return float(_up(hi / 100))


@dataclass(frozen=True, eq=False)
class NonlinearRegion:
    """Simultaneous outer coordinate bounds and per-enclosure diagnostics."""

    data: np.ndarray
    alpha: float
    z: float
    lower: np.ndarray
    upper: np.ndarray
    boxes: tuple

    def provider(self, targets, requested, *, common, numerical):
        """Return a strict precision callback for fit_partitions.

        targets indexes physical box coordinates in fitted target order.
        common(data, reference, fits, species, reactions) supplies common-
        parameter shifts or bounds. Supply numerical error and requested
        half-widths in these same units. Keep the experiment, units, target
        definitions and calibration fixed. Fit stationarity and stable rank
        are checked separately by fit_partitions.
        """
        idx = np.array(targets, copy=True)
        width, reserve = map(_array, (requested, numerical))
        if (
            idx.ndim != 1
            or idx.dtype.kind not in "iu"
            or len(set(idx)) != len(idx)
            or np.any(idx < 0)
            or np.any(idx >= self.lower.size)
            or width.shape != idx.shape
            or reserve.shape != idx.shape
            or np.any(width <= 0)
            or np.any(reserve < 0)
            or not callable(common)
        ):
            raise ValueError("require aligned physical targets, budgets and a shift callback")
        lower, upper = self.lower[idx], self.upper[idx]

        def half(rows):
            if not rows:
                raise ValueError("missing fit")
            center = _array(rows[-1].targets)
            if center.shape != idx.shape:
                raise ValueError("missing physical target")
            # Recenter the same outer set, including after data-dependent selection.
            radius = _up(np.maximum(center - lower, upper - center))
            if not np.isfinite(radius).all() or np.any(radius <= 0):
                raise ValueError("invalid physical half-width")
            return radius

        def precision(data, reference, fits, species, reactions):
            from .mkm.inverse.reduction import PrecisionBudget

            if not np.array_equal(self.data, _array(data)):
                raise ValueError("precision evidence belongs to different observations")
            full, reduced = half(reference), half(fits)
            args = deepcopy((data, reference, fits, species, reactions))
            shift = _array(common(*args))
            if shift.shape != idx.shape:
                raise ValueError("missing common shift")
            return PrecisionBudget(
                requested=width,
                full_half=full,
                reduced_half=reduced,
                numerical=reserve,
                common=shift,
                estimable=np.ones(idx.shape, dtype=bool),
                calibrated=True,
                simultaneous=True,
                strict=True,
            )

        return precision


def nonlinear_uncertainty(
    data,
    sigma,
    lower,
    upper,
    enclosures,
    *,
    calibrated,
    atol,
    alpha=0.05,
    observation_error=0.0,
    max_boxes=100000,
):
    """Project a simultaneous Gaussian observation band onto physical coordinates.

    Include all unknowns, including nuisance parameters, in a bounded
    physical box. For each plausible full model or grid supply a callable
    enclose(lo, hi) returning a pair of arrays in data shape that enclose
    every prediction throughout that box, including rounding errors. This
    property and coverage of the true model and parameters are assumptions.
    Corner samples alone generally do not suffice.

    Require externally calibrated marginal Gaussian standard deviations
    sigma. Correlation is allowed. Include bounds on bias and numerical
    error in observation_error. Both broadcast to data shape. Under these
    assumptions the probability of reporting bounds excluding any true
    coordinate is at most alpha for this fixed experiment.

    atol sets terminal box widths by coordinate. Keep all unresolved
    terminal boxes. Raise ValueError on search-bound contact, lack of an
    interior witness or exhaustion of max_boxes for any enclosure.
    """
    if calibrated is not True:
        raise ValueError("require calibrated Gaussian errors")
    alpha = _array(alpha)
    if alpha.ndim or not 0 < alpha < 1:
        raise ValueError("alpha must be a probability strictly between zero and one")
    y, lo, hi, tol = map(_array, (data, lower, upper, atol))
    if (
        lo.ndim != 1
        or hi.shape != lo.shape
        or tol.shape != lo.shape
        or np.any(lo >= hi)
        or np.any(tol <= 0)
        or np.any(tol >= hi - lo)
        or type(max_boxes) is not int
        or max_boxes < 1
    ):
        raise ValueError("require ordered physical bounds, positive resolution and box budget")
    s, bias = [np.broadcast_to(_array(v), y.shape) for v in (sigma, observation_error)]
    if np.any(s <= 0) or np.any(bias < 0):
        raise ValueError("require positive noise and nonnegative observation error")
    z = _critical(y.size, float(alpha))
    # Only the outer band can exclude a box. Only the inner band can witness one.
    outer = _up(_up(z * s) + bias)
    inner = _down(_down(z * s) + bias)
    L, U = _down(y - outer), _up(y + outer)
    left, right = _up(y - inner), _down(y + inner)
    if not np.isfinite(L).all() or not np.isfinite(U).all():
        raise ValueError("observation band overflow")
    if enclosures is None:
        raise ValueError("a full model enclosure is required")
    records = []
    for enclose in enclosures:
        if not callable(enclose):
            raise ValueError("require callable full model enclosures")
        pending = [(lo, hi)]
        low, high = hi, lo
        n = inside = undecided = 0
        while pending:
            a, b = pending.pop()
            n += 1
            if n > max_boxes:
                raise ValueError("unresolved subdivision budget")
            a.setflags(write=False)
            b.setflags(write=False)
            pair = enclose(a, b)
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("missing prediction enclosure")
            p, q = map(_array, pair)
            if p.shape != y.shape or q.shape != y.shape or np.any(p > q):
                raise ValueError("invalid prediction enclosure")
            if np.any(p > U) or np.any(q < L):
                continue
            if np.all(p >= left) and np.all(q <= right):
                inside += 1
            elif np.all(b - a <= tol):
                undecided += 1
            else:
                j = np.argmax((b - a) / tol)
                mid = a[j] / 2 + b[j] / 2
                if not a[j] < mid < b[j]:
                    raise ValueError("unresolved subdivision floor")
                end, start = b.copy(), a.copy()
                end[j] = start[j] = mid
                pending.extend(((a, end), (start, b)))
                continue
            low, high = np.minimum(low, a), np.maximum(high, b)
        if not inside:
            raise ValueError("empty or unresolved data-compatible region")
        if np.any(low <= lo) or np.any(high >= hi):
            raise ValueError("possible dependence on a parameter or nuisance bound")
        records.append(
            dict(
                visited=n,
                inner=inside,
                ambiguous_kept=undecided,
                lower=low.tolist(),
                upper=high.tolist(),
            )
        )
    if not records:
        raise ValueError("a full model enclosure is required")
    return NonlinearRegion(
        y,
        float(alpha),
        z,
        _array(np.min([r["lower"] for r in records], axis=0)),
        _array(np.max([r["upper"] for r in records], axis=0)),
        tuple(records),
    )
