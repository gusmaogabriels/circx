"""Dimensionless initial-value problems and independent trajectory references."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


@dataclass
class Problem:
    name: str
    times: np.ndarray
    initial: np.ndarray
    rhs: Callable
    reference: np.ndarray
    abs_budget: np.ndarray
    rel_budget: float
    first_step: float
    reference_check: float = 0.0


def stiff_chain():
    # A -> B -> C. Include observations on both time scales.
    times = np.r_[0.0, np.geomspace(1e-6, 5.0, 80)]
    a = np.exp(-1000 * times)
    b = (1000 / 999) * np.exp(-times) * (-np.expm1(-999 * times))
    reference = np.column_stack((a, b, 1 - a - b))

    def rhs(xp, y):
        return xp.stack((-1000 * y[0], 1000 * y[0] - y[1], y[1]))

    return Problem("stiff_chain", times, reference[0], rhs, reference,
                   np.full(3, 2e-7), 2e-4, 1e-5)


def heat_equation(nodes=16):
    # Central differences, homogeneous Dirichlet boundaries. Discrete sine
    # eigenvalues isolate the time integrator from the spatial truncation.
    times = np.r_[0.0, np.geomspace(1e-5, 0.3, 63)]
    x = np.arange(1, nodes + 1) / (nodes + 1)
    modes = np.array([1, 7])
    rates = 4 * (nodes + 1)**2 * np.sin(modes * np.pi / (2 * (nodes + 1)))**2
    shapes = np.sin(np.pi * modes[:, None] * x) * np.array([[1.0], [0.1]])
    reference = np.exp(-times[:, None] * rates) @ shapes

    def rhs(xp, y):
        extended = xp.pad(y, (1, 1))
        return (nodes + 1)**2 * (extended[2:] - 2 * y + extended[:-2])

    return Problem("heat_mol", times, reference[0], rhs, reference,
                   np.full(nodes, 2e-7), 2e-4, 1e-4)


def robertson(end=100.):
    times = np.r_[0.0, np.geomspace(1e-6, end, 96)]
    initial = np.array([1., 0., 0.])
    scale = np.array([2e-7, 2e-10, 2e-7])
    rel = 2e-4

    def rhs(xp, y):
        v = .04 * y[0] - 1e4 * y[1] * y[2]
        w = 3e7 * y[1]**2
        return xp.stack((-v, v - w, w))

    # LSODA is independent of the methods being scored on this case.
    def reference_at(rtol):
        s = solve_ivp(lambda t, y: rhs(np, y), (0., times[-1]), initial,
                      method="LSODA", t_eval=times, rtol=rtol, atol=rtol * 1e-4)
        if not s.success or not np.array_equal(s.t, times):
            raise RuntimeError("Robertson reference failed: " + s.message)
        return s.y.T

    ref = reference_at(1e-12)
    check = float(np.max(np.abs(ref - reference_at(1e-10)) / (scale + rel * np.abs(ref))))
    if not np.isfinite(check) or check > .01:
        raise ValueError(f"LSODA refinement consumed {check:.4g} of the acceptance budget")
    return Problem("robertson", times, initial, rhs, ref, scale, rel, 1e-6, check)


def coverage(x):
    return (1 + 3*x) / (4 + 3*x)


def langmuir():
    # Two reversible steps. Eliminate the surface balance to find x_A(W).
    times = np.r_[0., np.geomspace(1e-3, 1., 30)]
    x0 = .8

    def loading(x):
        return (x0 - x) / 3 + 13 / 27 * np.log((9*x0 - 1) / (9*x - 1))

    x = np.array([brentq(lambda a: loading(a) - w, .112, x0) for w in times])
    theta = coverage(x)
    ref = np.column_stack((x, 1-x, 1-theta, theta))

    def rhs(xp, y):
        return -(9*y - 1) / (4 + 3*y)

    return Problem("langmuir_pssh", times, np.array([x0]), rhs, ref,
                   np.full(4, 2e-7), 2e-4, 1e-3)
