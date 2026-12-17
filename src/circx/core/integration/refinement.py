"""Host-side convergence decisions at common coordinates."""

from dataclasses import dataclass
from numbers import Integral
import numpy as np


@dataclass(frozen=True)
class Refinement:
    """The last attempted grid and changes in units of the supplied tolerance.

    A failed result has no accepted solution. Infinity denotes a missing
    comparison or a rejected calculation.
    """

    success: bool
    grid: np.ndarray
    solution: object
    changes: tuple[float, ...]
    reason: str


def scaled_change(a, b, atol, rtol):
    """Maximum component change, with absolute and relative allowances."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not a.size:
        raise ValueError("compare nonempty arrays at identical coordinates")
    if not np.isrealobj(a) or not np.isrealobj(b):
        raise TypeError("observations must be real")
    atol, rtol = (np.broadcast_to(np.asarray(x, float), a.shape) for x in (atol, rtol))
    if not (np.all(np.isfinite(atol) & (atol > 0)) and np.all(np.isfinite(rtol) & (rtol >= 0))):
        raise ValueError("require finite atol > 0 and rtol >= 0")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return np.inf
    a, b = a.astype(float), b.astype(float)
    scale = atol + rtol * np.maximum(abs(a), abs(b))
    if not np.isfinite(scale).all():
        return np.inf
    return float(np.max(abs(a - b) / scale))


def coordinates(grid):
    a = np.asarray(grid)
    if a.ndim != 1 or len(a) < 2 or not np.isrealobj(a):
        raise ValueError("expected a real vector with at least two coordinates")
    a = a.astype(float)
    if not np.all(np.isfinite(a)) or np.any(np.diff(a) <= 0):
        raise ValueError("coordinates must be finite and strictly increasing")
    return a


def refine_mesh(solve, observe, *, grid, atol, rtol=0.0, max_refinements=8, consecutive=2):
    """Bisect a 1-D grid until successive predictions agree.

    solve(nodes) returns a candidate or None on numerical rejection.
    observe(candidate, original_indices) returns comparable real arrays.
    Use one independent refinement per axis and keep all other inputs fixed.
    """

    def measure(candidate, idx):
        value = np.asarray(observe(candidate, idx)).copy()
        return value if np.all(np.isfinite(value)) else None

    return _refine(
        solve,
        measure,
        lambda a, b: scaled_change(a, b, atol, rtol),
        grid,
        max_refinements,
        consecutive,
    )


def _refine(solve, measure, compare, grid, max_refinements, consecutive):
    """A missing solution or measurement resets the consecutive-pass count."""
    for n in (max_refinements, consecutive):
        if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
            raise ValueError("refinement counts must be positive integers")
    nodes = coordinates(grid)
    idx = np.arange(nodes.size)
    previous = None
    streak = 0
    history = []
    for level in range(max_refinements + 1):
        candidate = solve(nodes)
        value = None if candidate is None else measure(candidate, idx)
        change = np.inf
        if previous is not None and value is not None:
            change = compare(previous, value)
        history.append(change)
        streak = streak + 1 if change <= 1 else 0
        if streak >= consecutive:
            return Refinement(True, nodes, candidate, tuple(history), "converged")
        if level == max_refinements:
            break
        previous = value
        fine = np.empty(2 * len(nodes) - 1)
        fine[::2] = nodes
        fine[1::2] = nodes[:-1] * 0.5 + nodes[1:] * 0.5
        if np.any(np.diff(fine) <= 0):
            return Refinement(False, nodes, None, tuple(history), "coordinate precision exhausted")
        nodes, idx = fine, idx * 2
    reason = "solver or observation rejected" if value is None else "refinement budget exhausted"
    return Refinement(False, nodes, None, tuple(history), reason)
