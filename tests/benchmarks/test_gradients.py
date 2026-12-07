"""Autodiff-gradient verification for the PSSH steady-state solver.

The quantity under test is  d(theta*)/d(log k)  -- the sensitivity of a
pseudo-steady-state coverage to the interleaved log rate constants.  This is the
object the inverse problem (MLE / adjoint parameter estimation) actually
back-propagates, so a silent error here corrupts every fitted mechanism.

Two circx gradient paths are exercised:
  * FORWARD mode  -- ``jax.jacfwd`` straight through ``pssh.pssh_xl`` (unrolls the
    Newton ``while_loop``; reverse mode cannot, see below).
  * REVERSE mode  -- ``pssh_adjoint.pssh_xl_adjoint`` with ``jax.grad`` (implicit
    function theorem via ``custom_vjp``: one linear solve, no unrolling).

Oracles (independent of the solver AND of each other):
  1. EXACT closed-form gradient of the single-site Langmuir isotherm
     d theta_A/d log kf = +P K/(1+K P)^2   [Boudart].
  2. mpmath (60-digit) central difference of the exact 2-step closed form.
  3. central FINITE DIFFERENCE of the circx solve itself -- the requested
     metamorphic cross-check, guarded against the solve-residual noise floor.

Note: reverse-mode AD does NOT work through ``pssh_xl`` directly
(``lax.while_loop`` with dynamic trip count) -- attempting ``jax.grad`` on it
raises; that is exactly why ``pssh_xl_adjoint`` exists.  This module documents
that boundary with :func:`test_reverse_mode_needs_adjoint`.
"""
import numpy as np
import pytest

from tests.benchmarks import vandv
from tests.benchmarks.data import gradient_analytic as ga

pytestmark = pytest.mark.gradient


# ---------------------------------------------------------------------------
# Models  (interleaved fwd/rev columns; reactant order = -M where M<0)
# ---------------------------------------------------------------------------
def _one_site_model():
    import jax.numpy as jnp
    from circx.mkm.pssh import pssh
    M = jnp.array([[-1.,  1.],     # A_g
                   [-1.,  1.],     # *
                   [ 1., -1.]],    # A*
                  dtype=jnp.float64)
    return pssh(M, ["A_g", "*_s", "A*_s"], fnormalized=False)


def _two_step_model():
    import jax.numpy as jnp
    from circx.mkm.pssh import pssh
    #            r1f  r1r  r2f  r2r
    M = jnp.array([[-1.,  1.,  0.,  0.],   # A_g
                   [-1.,  1.,  0.,  0.],   # *
                   [ 1., -1., -1.,  1.],   # A*
                   [ 0.,  0.,  1., -1.]],  # B*
                  dtype=jnp.float64)
    return pssh(M, ["A_g", "*_s", "A*_s", "B*_s"], fnormalized=False)


# --- solve wrappers: log k  ->  surface coverage vector (order after gas) -----
_ATOL = 1e-13
_RTOL = 1e-13
_T = None  # set lazily


def _theta_one_site(mk, logk, P):
    import jax.numpy as jnp
    x0 = jnp.concatenate((jnp.array([P]), jnp.array([0.5, 0.5])))
    sol = mk.pssh_xl([logk], [x0, jnp.float64(300.0)],
                     max_iter=2000, atol=_ATOL, rtol=_RTOL)
    return sol["x"][mk.nobs:]                       # [theta_*, theta_A*]


def _theta_two_step(mk, logk, P):
    import jax.numpy as jnp
    x0 = jnp.concatenate((jnp.array([P]), jnp.array([1/3., 1/3., 1/3.])))
    sol = mk.pssh_xl([logk], [x0, jnp.float64(300.0)],
                     max_iter=2000, atol=_ATOL, rtol=_RTOL)
    return sol["x"][mk.nobs:]                       # [theta_*, theta_A*, theta_B*]


def _central_fd_jac(fn, x, eps):
    """Central finite-difference Jacobian of a vector fn at x (numpy)."""
    import jax.numpy as jnp
    x = jnp.asarray(x, dtype=jnp.float64)
    n = int(x.shape[0])
    cols = []
    for i in range(n):
        fp = np.asarray(fn(x.at[i].add(eps)), float)
        fm = np.asarray(fn(x.at[i].add(-eps)), float)
        cols.append((fp - fm) / (2.0 * eps))
    return np.stack(cols, axis=1)                   # (m, n)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def mk1():
    return _one_site_model()


@pytest.fixture(scope="module")
def mk2():
    return _two_step_model()


# ===========================================================================
# 1) Langmuir  --  circx gradient vs EXACT closed form
# ===========================================================================
@pytest.mark.verification
@pytest.mark.parametrize("K,P", [(2.0, 1.5), (0.1, 1.0), (10.0, 0.3), (1.0, 5.0)])
def test_langmuir_forward_grad_exact(mk1, K, P):
    """jax.jacfwd through pssh_xl reproduces d[theta]/d[log k] EXACTLY.

    Reference: d theta_A/d log kf = +P K/(1+K P)^2  [Boudart, closed form]."""
    import jax, jax.numpy as jnp
    kf, kr = K, 1.0
    logk = jnp.log(jnp.array([kf, kr], dtype=jnp.float64))
    J = np.asarray(jax.jacfwd(lambda lk: _theta_one_site(mk1, lk, P))(logk), float)
    J_ref = ga.langmuir_dtheta_dlogk(K, P)
    vandv.assert_close(J, J_ref, rtol=1e-7, atol=1e-11,
                       what=f"jacfwd d theta/d log k, Langmuir (K={K}, P={P})")


@pytest.mark.verification
@pytest.mark.parametrize("K,P", [(2.0, 1.5), (0.1, 1.0), (10.0, 0.3)])
def test_langmuir_adjoint_grad_exact(mk1, K, P):
    """Reverse-mode implicit-function-theorem adjoint (pssh_xl_adjoint + jax.grad)
    reproduces the EXACT gradient of each coverage component."""
    import jax, jax.numpy as jnp
    from circx.mkm.pssh_adjoint import pssh_xl_adjoint
    kf, kr = K, 1.0
    logk = jnp.log(jnp.array([kf, kr], dtype=jnp.float64))

    def theta_adj(lk):
        x0 = jnp.concatenate((jnp.array([P]), jnp.array([0.5, 0.5])))
        sol = pssh_xl_adjoint(mk1, [lk], [x0, jnp.float64(300.0)],
                              max_iter=2000, atol=_ATOL, rtol=_RTOL)
        return sol["x"][mk1.nobs:]

    J_ref = ga.langmuir_dtheta_dlogk(K, P)
    # one reverse pass per output component
    for comp in (0, 1):
        g = np.asarray(jax.grad(lambda lk: theta_adj(lk)[comp])(logk), float)
        vandv.assert_close(g, J_ref[comp], rtol=1e-7, atol=1e-11,
                           what=f"adjoint grad theta[{comp}], Langmuir (K={K}, P={P})")


# ===========================================================================
# 2) Langmuir  --  circx gradient vs mpmath oracle (independent precision)
# ===========================================================================
@pytest.mark.oracle
@pytest.mark.skipif(not vandv.mp_available(), reason="mpmath not installed")
def test_langmuir_forward_grad_mpmath(mk1):
    """Cross-check against a 60-digit mpmath derivative of the isotherm root
    (the oracle pattern for mechanisms with no closed form)."""
    import mpmath as mp
    import jax, jax.numpy as jnp
    K, P, kr = 3.0, 2.0, 1.0
    kf = K * kr
    logk = jnp.log(jnp.array([kf, kr], dtype=jnp.float64))
    J = np.asarray(jax.jacfwd(lambda lk: _theta_one_site(mk1, lk, P))(logk), float)

    mp.mp.dps = 60
    h = mp.mpf(10) ** (-25)

    def tA(lkf, lkr):                        # exact isotherm root theta_A
        k_f = mp.e ** lkf; k_r = mp.e ** lkr
        return k_f * P / (k_r + k_f * P)

    lkf, lkr = mp.log(kf), mp.log(kr)
    dA = np.array([float((tA(lkf + h, lkr) - tA(lkf - h, lkr)) / (2 * h)),
                   float((tA(lkf, lkr + h) - tA(lkf, lkr - h)) / (2 * h))])
    vandv.assert_close(J[1], dA, rtol=1e-7, atol=1e-11,
                       what="jacfwd d theta_A/d log k vs mpmath 60-digit oracle")


# ===========================================================================
# 3) Langmuir  --  circx gradient vs central FINITE DIFFERENCE (guarded)
# ===========================================================================
def test_langmuir_fd_noise_floor(mk1):
    """Central FD of the circx solve reproduces the autodiff gradient, and the FD
    error has the textbook U-shape:  O(eps^2) truncation for large eps, then a
    roundoff floor set by the solve residual (~atol=1e-13).  We (a) locate the
    reliable window, (b) assert autodiff sits inside it, (c) assert the floor is
    real (FD gets WORSE for eps below the window).  This is the gate that guards
    the FD comparison against the solve noise floor."""
    import jax, jax.numpy as jnp
    K, P, kr = 2.0, 1.5, 1.0
    kf = K * kr
    logk = jnp.log(jnp.array([kf, kr], dtype=jnp.float64))
    fn = jax.jit(lambda lk: _theta_one_site(mk1, lk, P))
    J_ad = np.asarray(jax.jacfwd(lambda lk: _theta_one_site(mk1, lk, P))(logk), float)

    eps_list = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    rel = {}
    for eps in eps_list:
        J_fd = _central_fd_jac(fn, logk, eps)
        rel[eps] = vandv.rel_err(J_fd, J_ad)

    # (a) truncation regime: halving-of-log-eps must drop error ~100x (order 2)
    #     use the clean decade pairs before the floor.
    for big, small in [(1e-1, 1e-2), (1e-2, 1e-3), (1e-3, 1e-4)]:
        ratio = rel[big] / rel[small]
        assert ratio > 30.0, (
            f"central FD not showing 2nd-order truncation between eps={big} and "
            f"{small}: err {rel[big]:.2e}->{rel[small]:.2e} (ratio {ratio:.1f}, "
            f"expected ~100)")

    # (b) reliable window: there exists an eps where FD ~ autodiff to <1e-8
    best_eps = min(rel, key=rel.get)
    assert rel[best_eps] < 1e-8, (
        f"no reliable FD window: best rel err {rel[best_eps]:.2e} at eps={best_eps}")

    # (c) the noise floor is REAL: the smallest step is worse than the best step
    assert rel[1e-8] > rel[best_eps], (
        f"expected a roundoff floor: rel@1e-8={rel[1e-8]:.2e} should exceed "
        f"best={rel[best_eps]:.2e} at eps={best_eps}")

    # report the reliable window (visible with -s)
    reliable = sorted(e for e in eps_list if rel[e] < 1e-8)
    print(f"\n[Langmuir FD] autodiff-vs-FD reliable window eps in "
          f"[{min(reliable):.0e}, {max(reliable):.0e}]; best rel {rel[best_eps]:.2e} "
          f"@ eps={best_eps:.0e}; floor@1e-8 {rel[1e-8]:.2e}")


@pytest.mark.parametrize("K,P", [(2.0, 1.5), (0.5, 3.0)])
def test_langmuir_fd_matches_autodiff(mk1, K, P):
    """Point gate: at a step inside the reliable window the central FD of the
    circx solve agrees with circx autodiff.  (Guarded per the noise-floor study;
    eps=1e-5 is comfortably above the ~1e-13 solve-residual floor.)"""
    import jax, jax.numpy as jnp
    kf, kr = K, 1.0
    logk = jnp.log(jnp.array([kf, kr], dtype=jnp.float64))
    fn = jax.jit(lambda lk: _theta_one_site(mk1, lk, P))
    J_ad = np.asarray(jax.jacfwd(lambda lk: _theta_one_site(mk1, lk, P))(logk), float)
    J_fd = _central_fd_jac(fn, logk, eps=1e-5)
    assert vandv.rel_err(J_fd, J_ad) < 1e-6, "central FD disagrees with autodiff"
    vandv.assert_close(J_fd, J_ad, rtol=1e-5, atol=1e-9,
                       what=f"central FD vs autodiff, Langmuir (K={K}, P={P})")


# ===========================================================================
# 4) 2-step sequential  --  forward vs reverse, both vs oracles + FD
# ===========================================================================
@pytest.mark.verification
@pytest.mark.skipif(not vandv.mp_available(), reason="mpmath not installed")
def test_two_step_forward_grad_mpmath(mk2):
    """jax.jacfwd through the 2-step PSSH solve vs a 60-digit mpmath derivative of
    the exact closed form theta(K1,K2,P).  Independent of solver AND of JAX AD."""
    import jax, jax.numpy as jnp
    P = 1.5
    kf1, kr1, kf2, kr2 = 2.0, 1.0, 3.0, 1.5
    logk = jnp.log(jnp.array([kf1, kr1, kf2, kr2], dtype=jnp.float64))

    # sanity: solve reproduces the closed-form coverages
    theta = np.asarray(_theta_two_step(mk2, logk, P), float)
    theta_ref = ga.two_step_theta(kf1/kr1, kf2/kr2, P)
    vandv.assert_close(theta, theta_ref, rtol=1e-10, atol=1e-12,
                       what="2-step coverages vs closed form")

    J = np.asarray(jax.jacfwd(lambda lk: _theta_two_step(mk2, lk, P))(logk), float)
    J_ref = ga.two_step_dtheta_dlogk_mp(np.asarray(logk, float), P, dps=60)
    vandv.assert_close(J, J_ref, rtol=1e-7, atol=1e-11,
                       what="2-step jacfwd d theta/d log k vs mpmath oracle")


@pytest.mark.metamorphic
def test_two_step_adjoint_equals_forward(mk2):
    """Reverse-mode adjoint gradient == forward-mode jacfwd for every
    (coverage, log k) pair (the two circx paths must be consistent)."""
    import jax, jax.numpy as jnp
    from circx.mkm.pssh_adjoint import pssh_xl_adjoint
    P = 1.5
    logk = jnp.log(jnp.array([2.0, 1.0, 3.0, 1.5], dtype=jnp.float64))

    J_fwd = np.asarray(jax.jacfwd(lambda lk: _theta_two_step(mk2, lk, P))(logk), float)

    def theta_adj(lk):
        x0 = jnp.concatenate((jnp.array([P]), jnp.array([1/3., 1/3., 1/3.])))
        sol = pssh_xl_adjoint(mk2, [lk], [x0, jnp.float64(300.0)],
                              max_iter=2000, atol=_ATOL, rtol=_RTOL)
        return sol["x"][mk2.nobs:]

    J_rev = np.stack(
        [np.asarray(jax.grad(lambda lk: theta_adj(lk)[c])(logk), float)
         for c in range(3)], axis=0)
    vandv.assert_close(J_rev, J_fwd, rtol=1e-9, atol=1e-12,
                       what="2-step adjoint(reverse) vs jacfwd(forward) Jacobian")


@pytest.mark.parametrize("eps", [1e-4, 1e-5, 1e-6])
def test_two_step_fd_matches_autodiff(mk2, eps):
    """Central FD of the 2-step circx solve matches circx autodiff across the
    reliable step window (guarded against the solve noise floor)."""
    import jax, jax.numpy as jnp
    P = 1.5
    logk = jnp.log(jnp.array([2.0, 1.0, 3.0, 1.5], dtype=jnp.float64))
    fn = jax.jit(lambda lk: _theta_two_step(mk2, lk, P))
    J_ad = np.asarray(jax.jacfwd(lambda lk: _theta_two_step(mk2, lk, P))(logk), float)
    J_fd = _central_fd_jac(fn, logk, eps=eps)
    assert vandv.rel_err(J_fd, J_ad) < 1e-6, (
        f"2-step central FD disagrees with autodiff at eps={eps}")


# ===========================================================================
# 5) Boundary documentation: reverse mode requires the adjoint wrapper
# ===========================================================================
@pytest.mark.metamorphic
def test_reverse_mode_needs_adjoint(mk1):
    """jax.grad straight through pssh_xl must RAISE (dynamic-trip while_loop is
    not reverse-differentiable) -- this is the failure mode pssh_xl_adjoint fixes.
    Guards against a future refactor silently breaking the adjoint contract."""
    import jax, jax.numpy as jnp
    logk = jnp.log(jnp.array([2.0, 1.0], dtype=jnp.float64))
    with pytest.raises(Exception):
        jax.grad(lambda lk: _theta_one_site(mk1, lk, 1.5)[1])(logk)
