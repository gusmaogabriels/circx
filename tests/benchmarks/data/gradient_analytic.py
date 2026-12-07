"""Exact / arbitrary-precision oracles for autodiff-gradient verification.

The quantity under test is the sensitivity of a PSSH steady-state coverage to the
(interleaved log) rate constants,  d(theta*)/d(log k).  Because the mechanisms
below have closed-form steady states, their gradients are *exact* elementary
derivatives -- an unimpeachable oracle that is completely independent of the
circx solver and of JAX's autodiff.

References
----------
[Boudart]  M. Boudart, "Kinetics of Chemical Processes", Butterworth, 1991.
           Single-site Langmuir isotherm  theta_A = K P / (1 + K P).

Mechanisms
----------
1-site Langmuir           A_g + * <-> A*
    log k = [log kf, log kr],  K = kf/kr.

2-step sequential         A_g + * <-> A*  ,  A* <-> B*
    log k = [log kf1, log kr1, log kf2, log kr2],  K1 = kf1/kr1, K2 = kf2/kr2.
    theta_* = 1/D, theta_A = K1 P/D, theta_B = K1 K2 P/D,
    with D = 1 + K1 P + K1 K2 P.
"""
import numpy as np


# ---------------------------------------------------------------------------
# 1-site Langmuir  --  exact closed-form gradient
# ---------------------------------------------------------------------------
def langmuir_theta(K, P):
    """[theta_*, theta_A*] for the single-site isotherm."""
    tA = (K * P) / (1.0 + K * P)
    return np.array([1.0 - tA, tA])


def langmuir_dtheta_dlogk(K, P):
    """EXACT d[theta_*, theta_A*]/d[log kf, log kr]  (2x2 Jacobian).

    With K = exp(log kf - log kr):  theta_A = K P/(1+K P),
        d theta_A / d(log kf) = +P K/(1+K P)^2 ,
        d theta_A / d(log kr) = -P K/(1+K P)^2 ,
    and theta_* = 1 - theta_A so its row is the negation. [Boudart]"""
    d = (P * K) / (1.0 + K * P) ** 2
    return np.array([[-d, +d],    # d theta_* / d[log kf, log kr]
                     [+d, -d]])   # d theta_A* / d[log kf, log kr]


# ---------------------------------------------------------------------------
# 2-step sequential  --  closed form (values) + mpmath-differentiated oracle
# ---------------------------------------------------------------------------
def two_step_theta(K1, K2, P):
    """[theta_*, theta_A*, theta_B*] for A_g+*<->A*, A*<->B*."""
    D = 1.0 + K1 * P + K1 * K2 * P
    return np.array([1.0 / D, K1 * P / D, K1 * K2 * P / D])


def _two_step_theta_mp(logk, P, mp):
    """theta(log k) evaluated in mpmath at the current working precision."""
    u1, v1, u2, v2 = logk
    K1 = mp.e ** (u1 - v1)
    K2 = mp.e ** (u2 - v2)
    Pv = mp.mpf(P)
    D = 1 + K1 * Pv + K1 * K2 * Pv
    return [1 / D, K1 * Pv / D, K1 * K2 * Pv / D]


def two_step_dtheta_dlogk_mp(logk, P, dps=60):
    """Independent-precision oracle for the (3x4) Jacobian d theta/d log k.

    Central differences of the exact closed form, evaluated at `dps` digits with a
    tiny step -- the roundoff floor is ~10^-dps, so with h=1e-25 the O(h^2)
    truncation dominates at ~1e-50: far below float64.  Independent of both the
    circx solver and JAX autodiff."""
    import mpmath as mp
    mp.mp.dps = dps
    lk = [mp.mpf(float(v)) for v in logk]
    h = mp.mpf(10) ** (-25)
    J = np.zeros((3, 4))
    for j in range(4):
        lp = list(lk); lp[j] = lp[j] + h
        lm = list(lk); lm[j] = lm[j] - h
        tp = _two_step_theta_mp(lp, P, mp)
        tm = _two_step_theta_mp(lm, P, mp)
        for i in range(3):
            J[i, j] = float((tp[i] - tm[i]) / (2 * h))
    return J
