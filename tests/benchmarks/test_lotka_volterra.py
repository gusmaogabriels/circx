"""Lotka-Volterra (stiff, eps=1e-3) validation against known dynamics.

The eps-scaled predator-prey system
    dx/dt = x (1 - y),   dy/dt = (1/eps) y (x - 1)
is a closed-orbit conservative system with the exact first integral
    H(x,y) = x - ln x + eps (y - ln y)   [Volterra 1926; Hairer & Wanner II].

circx's solve_lotka_volterra is validated against:
  1. the EXACT invariant, recomputed independently along the whole trajectory
     (not the solver's own reported residual), and
  2. an INDEPENDENT scipy Radau integration at rtol=1e-10 of the same ODE: the
     oscillation period (peak-to-peak in x) must match.
Endpoint-at-t=20 is intentionally NOT compared: over ~90 periods a 0.1% period
error becomes a large phase shift, so period + invariant are the invariant-safe
observables for a limit cycle.
"""
import numpy as np
import pytest

from tests.benchmarks import vandv

EPS = 1e-3
Y0 = np.array([1.0, 0.1])


def _H(xy):
    x = np.maximum(xy[..., 0], 1e-300)
    y = np.maximum(xy[..., 1], 1e-300)
    return x - np.log(x) + EPS * (y - np.log(y))


def _lv_rhs(t, u):
    x, y = u
    return [x * (1.0 - y), (1.0 / EPS) * y * (x - 1.0)]


def _period_from_peaks(t, x):
    """Mean spacing between successive local maxima of x (the prey peak). The
    orbit here is small-amplitude around the fixed point (1,1), so the peak
    threshold is data-driven (upper 60% of the excursion), not a fixed level."""
    thr = x.min() + 0.6 * (x.max() - x.min())
    hi = (x[1:-1] > x[:-2]) & (x[1:-1] > x[2:]) & (x[1:-1] > thr)
    tp = t[1:-1][hi]
    assert len(tp) >= 3, f"need >=3 prey peaks to estimate a period, got {len(tp)}"
    return float(np.mean(np.diff(tp))), tp


@pytest.fixture(scope="module")
def sol():
    from benchmarks.standard_dae import circx_standard as C
    return C.solve_lotka_volterra()


@pytest.mark.conservation
def test_lotka_invariant_conserved_along_trajectory(sol):
    """The exact Volterra invariant H must hold at EVERY point (independently
    recomputed), not just be reported conserved by the solver."""
    y = np.array(sol["y"])
    H = _H(y)
    H0 = _H(Y0)
    drift = float(np.max(np.abs(H - H0)))
    assert drift < 1e-5, f"Lotka invariant drift {drift:.2e} (H0={H0:.6f})"


@pytest.mark.literature
def test_lotka_period_matches_scipy_radau(sol):
    """circx's oscillation period must match an independent tight scipy Radau
    integration of the same ODE."""
    from scipy.integrate import solve_ivp
    t = np.array(sol["t"]); x = np.array(sol["y"])[:, 0]
    p_cspax, _ = _period_from_peaks(t, x)

    tg = np.linspace(0.0, 20.0, 40001)
    ref = solve_ivp(_lv_rhs, (0.0, 20.0), Y0, method="Radau",
                    rtol=1e-10, atol=1e-12, t_eval=tg, dense_output=False)
    assert ref.success, "scipy Radau reference failed"
    p_ref, _ = _period_from_peaks(tg, ref.y[0])

    vandv.assert_close(p_cspax, p_ref, rtol=2e-2,
                       what=f"Lotka period cspax {p_cspax:.5f} vs scipy Radau {p_ref:.5f}")


@pytest.mark.literature
def test_lotka_amplitude_matches_scipy(sol):
    """Prey/predator excursions must match the independent reference orbit."""
    from scipy.integrate import solve_ivp
    x = np.array(sol["y"])[:, 0]; y = np.array(sol["y"])[:, 1]
    tg = np.linspace(0.0, 20.0, 40001)
    ref = solve_ivp(_lv_rhs, (0.0, 20.0), Y0, method="Radau",
                    rtol=1e-10, atol=1e-12, t_eval=tg)
    vandv.assert_close(x.max(), ref.y[0].max(), rtol=3e-2, what="Lotka prey peak x_max")
    vandv.assert_close(x.min(), ref.y[0].min(), rtol=5e-2, what="Lotka prey trough x_min")
