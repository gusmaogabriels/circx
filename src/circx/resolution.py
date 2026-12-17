"""Host-side resolution decisions for a fixed experiment."""

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

from .measurements import _comparison, _real


@dataclass(frozen=True)
class Check:
    """Worst reading and target errors in multiples of the allowed changes."""

    grid: tuple[int, int]
    axis: str
    reading: float
    target: float
    model: str = "full"
    sensitivity: float = 0.0

    @property
    def passed(self):
        return max(self.reading, self.target, self.sensitivity) <= 1.0


@dataclass(frozen=True)
class Resolution:
    success: bool
    reason: str
    grid: tuple[int, int]
    model: str | None
    solution: Any
    checks: tuple[Check, ...]


def resolve_experiment(
    solve,
    observe,
    *,
    grid,
    limits,
    budget,
    sigma=None,
    covariance=None,
    target=None,
    target_atol=None,
    noise_radius=None,
    jacobian_atol=None,
    rcond=None,
    consecutive=2,
    reductions=None,
):
    """Select space and time resolution, then optionally a screened approximation.

    solve(nx, nt) returns a full solution or None on failure. Positive integer
    resolutions double independently up to inclusive limits. observe(solution)
    returns matched readings. Optional target(solution) returns the reading
    Jacobian, scalar target and its gradient, as in refine_measurements.
    jacobian_atol optionally limits changes in each reading sensitivity to
    the fitted coordinates, including full versus reduced comparisons.
    A reduction maps (nx, nt, full_solution) to a validated solution or None
    after local screening. Candidates are tried in mapping order. Return the
    first passing model at the finest corner, falling back to full chemistry.

    This empirical pilot runs outside autodiff. Reuse physical coordinates,
    parameters, observation times, and nuisance terms across all solves.
    """
    nx, nt = grid
    mx, mt = limits
    for x in (nx, nt, mx, mt, consecutive):
        if isinstance(x, bool) or not isinstance(x, Integral) or x < 1:
            raise ValueError("resolutions, limits and consecutive must be positive integers")
    nx, nt, mx, mt = map(int, (nx, nt, mx, mt))
    if nx > mx or nt > mt:
        raise ValueError("starting grid exceeds limits")
    candidates = {} if reductions is None else reductions
    if any(not isinstance(k, str) or not k or k == "full" for k in candidates):
        raise ValueError("use distinct reduction names other than full")
    measure, gap = _comparison(
        lambda sol, _: observe(sol),
        budget,
        sigma,
        covariance,
        None if target is None else lambda sol, _: target(sol),
        target_atol,
        noise_radius,
        rcond,
    )
    if jacobian_atol is not None:
        jacobian_atol = _real(jacobian_atol, "jacobian_atol")
        if target is None or not np.all(np.isfinite(jacobian_atol) & (jacobian_atol > 0)):
            raise ValueError("jacobian_atol needs a target and positive finite tolerances")
    log = []
    cache = {}
    streak = 0

    def check(axis, pairs, model="full"):
        errors = [gap(a, b) for a, b in pairs]
        sensitivity = 0.0
        if jacobian_atol is not None:
            atol = np.broadcast_to(jacobian_atol, pairs[0][0][1].shape)
            sensitivity = float(max(np.max(abs(a[1] - b[1]) / atol) for a, b in pairs))
        row = Check(
            (nx, nt),
            axis,
            max(e.reading for e in errors),
            max(e.target for e in errors),
            model,
            sensitivity,
        )
        log.append(row)
        return row.passed

    while 2 * nx <= mx and 2 * nt <= mt:
        corners = [(nx, nt), (2 * nx, nt), (nx, 2 * nt), (2 * nx, 2 * nt)]
        cache = {k: cache[k] for k in corners if k in cache}
        for k in corners:
            if k not in cache:
                sol = solve(*k)
                data = None if sol is None else measure(sol, None)
                if data is None:
                    return Resolution(False, "invalid full solve", k, None, None, tuple(log))
                cache[k] = sol, data
        a, b, c, d = records = [cache[k][1] for k in corners]
        space = check("space", [(a, b), (c, d)])
        time = check("time", [(a, c), (b, d)])
        joint = check("diagonals", [(a, d), (b, c)])
        streak = streak + 1 if space and time and joint else 0
        if streak >= consecutive:
            # Compare every reduced corner to every full corner, including
            # combined discretization and reduction drift, and to its peers.
            for name, reduce in candidates.items():
                previous = list(records)
                for k in corners:
                    alt = reduce(*k, cache[k][0])
                    data = None if alt is None else measure(alt, None)
                    if data is None:
                        log.append(Check(k, "unavailable", float("inf"), float("inf"), name))
                        break
                    previous.append(data)
                else:
                    pairs = [(v, w) for j, v in enumerate(previous) if j >= 4 for w in previous[:j]]
                    if check("replay", pairs, name):
                        return Resolution(True, "passed", corners[-1], name, alt, tuple(log))
            return Resolution(
                True, "passed", corners[-1], "full", cache[corners[-1]][0], tuple(log)
            )
        # A diagonal discrepancy with passing edges, or a confirmation
        # round, requires a fresh rectangle at twice both resolutions.
        if space == time:
            nx, nt = 2 * nx, 2 * nt
        elif space:
            nt *= 2
        else:
            nx *= 2
    return Resolution(False, "resolution limit", (nx, nt), None, None, tuple(log))
