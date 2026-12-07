"""PSSH (pseudo-steady-state) algebraic-solver validation.

The Newton PSSH solver (circx.mkm.pssh.pssh_xl) is validated against:
  1. the single-site Langmuir isotherm closed form  theta_A* = K P /(1 + K P)
     [Boudart, Kinetics of Chemical Processes], and
  2. an arbitrary-precision (mpmath) root of the same PSSH residual (the oracle
     pattern used for mechanisms with no closed form).

Mechanism (1 site):  A_g + * <-> A*  (forward col 0, reverse col 1).
"""
import numpy as np
import pytest

from tests.benchmarks import vandv


def _one_site_model():
    import jax.numpy as jnp
    from circx.mkm.pssh import pssh
    M = jnp.array([[-1.,  1.],    # A_g
                   [-1.,  1.],    # *   (empty site)
                   [ 1., -1.]],   # A*
                  dtype=jnp.float64)
    sps = ["A_g", "*_s", "A*_s"]          # surface order after gas: [*, A*]
    return pssh(M, sps, fnormalized=False)


def _cspax_coverage(mk, kf, kr, P_A):
    import jax.numpy as jnp
    logk = jnp.log(jnp.array([kf, kr], dtype=jnp.float64))
    x0 = jnp.concatenate((jnp.array([P_A]), jnp.array([0.5, 0.5])))
    sol = mk.pssh_xl([logk], [x0, jnp.float64(300.0)],
                     max_iter=1000, atol=1e-13, rtol=1e-13)
    return np.array(sol["x"][mk.nobs:])   # [theta_*, theta_A*]


@pytest.fixture(scope="module")
def mk():
    return _one_site_model()


@pytest.mark.literature
@pytest.mark.parametrize("K,P", [(2.0, 1.5), (0.1, 1.0), (10.0, 0.3), (1.0, 5.0)])
def test_langmuir_closed_form(mk, K, P):
    """circx Newton PSSH must reproduce theta_A* = K P/(1+K P) exactly."""
    kf, kr = K, 1.0                       # K = kf/kr
    theta = _cspax_coverage(mk, kf, kr, P)
    theta_star, theta_A = theta[0], theta[1]
    langmuir = K * P / (1.0 + K * P)
    vandv.assert_close(theta_A, langmuir, rtol=1e-9,
                       what=f"Langmuir theta_A* (K={K}, P={P})")
    vandv.assert_sums_to_one(theta, atol=1e-10, what="site balance")


@pytest.mark.oracle
@pytest.mark.skipif(not vandv.mp_available(), reason="mpmath not installed")
def test_pssh_matches_mpmath_oracle(mk):
    """Cross-check the PSSH root against a 50-digit mpmath Newton (the oracle used
    where no closed form exists). Residual: k_f P theta_* - k_r theta_A* = 0 with
    theta_* + theta_A* = 1."""
    K, P, kr = 3.0, 2.0, 1.0
    kf = K * kr
    theta = _cspax_coverage(mk, kf, kr, P)          # [theta_*, theta_A*]

    def resid(u):                                    # u = [theta_A*], theta_* = 1-u
        tA = u[0]
        return [kf * P * (1.0 - tA) - kr * tA]
    root = vandv.newton_root_mp(resid, [0.5], dps=50)
    vandv.assert_close(theta[1], root[0], rtol=1e-9,
                       what="PSSH theta_A* vs mpmath 50-digit oracle")
