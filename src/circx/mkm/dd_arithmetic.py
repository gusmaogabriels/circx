"""Double-double arithmetic primitives for JAX.

Each value is stored as (hi, lo) where the true value is hi + lo,
with |lo| <= ulp(hi)/2. This gives ~32 significant digits using
only float64 operations. All functions are JIT-compatible.

Based on: Hida, Li, Bailey (2001) "Library for Double-Double and
Quad-Double Arithmetic", and jorbit's JAX implementation.
"""

import math
import jax
import jax.numpy as jnp
from jax import jit
from functools import partial


# ═══════════════════════════════════════════════════════
# DD constants (computed once at import time as Python floats)
# ═══════════════════════════════════════════════════════
_DD_LN2_HI = math.log(2)
_DD_LN2_LO = 2.3190468138462996e-17   # = log(2) - float64(log(2)), verified vs mpmath

# 1/n! as (hi, lo) DD pairs — hi = float(1/n!), lo = 1/n! - float(1/n!)
_DD_INV_FACT = [
    (1.0, 0.0),                                                    # 1/1!
    (0.5, 0.0),                                                    # 1/2!
    (1.666666666666666574e-01,  9.251858538542970657e-18),         # 1/3!
    (4.166666666666666435e-02,  2.312964634635742664e-18),         # 1/4!
    (8.333333333333333218e-03,  1.156482317317871380e-19),         # 1/5!
    (1.388888888888888942e-03, -5.300543954373577059e-20),         # 1/6!
    (1.984126984126984125e-04,  1.720955829342070529e-22),         # 1/7!
    (2.480158730158730157e-05,  2.151194786677588161e-23),         # 1/8!
    (2.755731922398589251e-06, -1.858393274046472081e-22),         # 1/9!
]


# ═══════════════════════════════════════════════════════
# Error-free transformations
# ═══════════════════════════════════════════════════════

def two_sum(a, b):
    """a + b = s + e exactly. 6 flops."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def two_product(a, b):
    """a * b = p + e exactly. Veltkamp-Dekker splitting. ~17 flops."""
    p = a * b
    sp = (1 << 27) + 1.0
    a_s = sp * a; a_hi = a_s - (a_s - a); a_lo = a - a_hi
    b_s = sp * b; b_hi = b_s - (b_s - b); b_lo = b - b_hi
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


# ═══════════════════════════════════════════════════════
# Double-double arithmetic: (hi, lo) pairs
# ═══════════════════════════════════════════════════════

def dd_add(a_hi, a_lo, b_hi, b_lo):
    """(a_hi + a_lo) + (b_hi + b_lo) = (s_hi, s_lo)."""
    s1, e1 = two_sum(a_hi, b_hi)
    s2, e2 = two_sum(a_lo, b_lo)
    s1, e3 = two_sum(s1, e1 + s2)
    return s1, e3 + e2


def dd_mul(a_hi, a_lo, b_hi, b_lo):
    """(a_hi + a_lo) * (b_hi + b_lo) = (p_hi, p_lo)."""
    p, e = two_product(a_hi, b_hi)
    e = e + (a_hi * b_lo + a_lo * b_hi)
    p, e = two_sum(p, e)
    return p, e


def dd_div(a_hi, a_lo, b_hi, b_lo):
    """(a_hi + a_lo) / (b_hi + b_lo) = (q_hi, q_lo)."""
    q1 = a_hi / b_hi
    # Residual: a - q1*b
    p, e = two_product(q1, b_hi)
    r_hi = a_hi - p
    r_lo = a_lo - e - q1 * b_lo
    q2 = (r_hi + r_lo) / b_hi
    return two_sum(q1, q2)


def dd_exp(a_hi, a_lo):
    """exp(a_hi + a_lo) in double-double precision (QD algorithm).

    Uses argument reduction + Taylor + 9 squarings.
    Achieves ~31 significant digits. JIT-compatible.
    """
    # Argument reduction: a = m*ln2 + r
    # Handle both scalar and 1-d array inputs
    a_hi = jnp.asarray(a_hi, dtype=jnp.float64)
    a_lo = jnp.asarray(a_lo, dtype=jnp.float64)

    # Unified path: works for scalar, array, eager, JIT, and scan.
    # The ONLY issue was jnp.exp2 (inexact for integers).
    # Fix: jnp.ldexp (exact). jnp.round + Dekker split = fine.
    if a_hi.ndim >= 1:
        # Array: vmap over elements
        return jax.vmap(dd_exp)(a_hi, a_lo)

    # Overflow/underflow guard (works for both concrete and traced)
    is_underflow = a_hi < -709.0
    is_overflow = a_hi > 709.0

    m = jnp.round(a_hi / _DD_LN2_HI)

    ml_hi, ml_lo = dd_mul(-m, jnp.float64(0.0),
                           jnp.float64(_DD_LN2_HI), jnp.float64(_DD_LN2_LO))
    r_hi, r_lo = dd_add(a_hi, a_lo, ml_hi, ml_lo)
    r_hi = r_hi / jnp.float64(512.0)
    r_lo = r_lo / jnp.float64(512.0)

    # Horner evaluation of expm1(r/512)
    s_hi = jnp.float64(_DD_INV_FACT[8][0])
    s_lo = jnp.float64(_DD_INV_FACT[8][1])
    for i in range(7, -1, -1):
        s_hi, s_lo = dd_mul(s_hi, s_lo, r_hi, r_lo)
        s_hi, s_lo = dd_add(s_hi, s_lo,
                             jnp.float64(_DD_INV_FACT[i][0]),
                             jnp.float64(_DD_INV_FACT[i][1]))
    s_hi, s_lo = dd_mul(s_hi, s_lo, r_hi, r_lo)

    # 9 repeated squarings: (1+s)^512 - 1
    for _ in range(9):
        sq_hi, sq_lo = dd_mul(s_hi, s_lo, s_hi, s_lo)
        s_hi, s_lo = dd_add(jnp.float64(2.0) * s_hi,
                             jnp.float64(2.0) * s_lo,
                             sq_hi, sq_lo)

    # exp(r) = 1 + s, then scale by 2^m (exact via ldexp)
    e_hi, e_lo = dd_add(jnp.float64(1.0), jnp.float64(0.0), s_hi, s_lo)
    scale = jnp.ldexp(1.0, m.astype(jnp.int32))
    out_hi, out_lo = dd_mul(scale, jnp.float64(0.0), e_hi, e_lo)
    # Handle overflow/underflow
    out_hi = jnp.where(is_underflow, 0.0, out_hi)
    out_lo = jnp.where(is_underflow, 0.0, out_lo)
    out_hi = jnp.where(is_overflow, jnp.inf, out_hi)
    out_lo = jnp.where(is_overflow, 0.0, out_lo)
    return out_hi, out_lo


def dd_lstsq(A, b_hi, b_lo, n_refine=3, A_lo=None):
    """Least-squares solve A @ x = b with dd-precision iterative refinement.

    A is float64 (n, m) for the inner lstsq solve.
    A_lo is optional dd low part (n, m) — used for dd-precise residual.
    b is dd (n,). Returns x as dd (m,).

    Algorithm (classical iterative refinement):
      1. Solve A @ x0 = b_hi in float64 (initial guess)
      2. Compute residual r = b - A_dd @ x0 in dd precision
      3. Solve A @ dx = r_f64 in float64
      4. Accumulate x = x0 + dx in dd
      5. Repeat steps 2-4
    """
    A_hi = jnp.asarray(A)
    if A_lo is None:
        A_lo_use = jnp.zeros_like(A_hi)
    else:
        A_lo_use = jnp.asarray(A_lo)

    # Step 1: initial float64 solve
    x0 = jnp.linalg.lstsq(A_hi, b_hi, rcond=1e-20)[0]
    x_hi, x_lo = x0, jnp.zeros_like(x0)

    n = A_hi.shape[0]
    m = A_hi.shape[1]

    # Iterative refinement
    for _ in range(n_refine):
        # Step 2: residual r = b - A_dd @ x_dd in FULL dd
        # A_dd @ x_dd: each row is dd dot product
        def row_dot(row_idx):
            a_row_hi = A_hi[row_idx]
            a_row_lo = A_lo_use[row_idx]
            return dd_dot(a_row_hi, a_row_lo, x_hi, x_lo)

        Ax_hi, Ax_lo = jax.vmap(row_dot)(jnp.arange(n))

        # r = b - A@x in dd
        r_hi, r_lo = dd_add(b_hi, b_lo, -Ax_hi, -Ax_lo)

        # Step 3: solve correction in float64
        r_f64 = r_hi + r_lo
        dx = jnp.linalg.lstsq(A_hi, r_f64, rcond=1e-20)[0]

        # Step 4: accumulate x += dx in dd
        x_hi, x_lo = dd_add(x_hi, x_lo, dx, jnp.zeros_like(dx))

    return x_hi, x_lo


def dd_log(x):
    """log(x) in double-double precision from float64 input.

    Uses Halley iteration with dd_exp to refine float64 log(x) to ~32 digits.
    Halley's method for f(y) = exp(y) - x:
        y_{n+1} = y_n + 2*(x - exp(y_n)) / (x + exp(y_n))

    Converges cubically. 2 iterations from float64 seed gives ~48 digits
    (more than enough for DD's 32).
    """
    x = jnp.asarray(x, dtype=jnp.float64)
    if x.ndim >= 1:
        return jax.vmap(dd_log)(x)

    # Seed: float64 log
    y_hi = jnp.log(jnp.maximum(x, jnp.float64(1e-300)))
    y_lo = jnp.float64(0.0)

    # 2 Halley iterations (cubic convergence: 16 → 48 digits)
    for _ in range(2):
        # exp(y) in DD
        e_hi, e_lo = dd_exp(y_hi, y_lo)

        # numerator: 2*(x - exp(y)) in DD
        diff_hi, diff_lo = dd_add(x, jnp.float64(0.0), -e_hi, -e_lo)
        num_hi, num_lo = dd_mul(jnp.float64(2.0), jnp.float64(0.0),
                                 diff_hi, diff_lo)

        # denominator: x + exp(y) in DD
        den_hi, den_lo = dd_add(x, jnp.float64(0.0), e_hi, e_lo)

        # correction: num / den in DD
        corr_hi, corr_lo = dd_div(num_hi, num_lo, den_hi, den_lo)

        # y = y + correction
        y_hi, y_lo = dd_add(y_hi, y_lo, corr_hi, corr_lo)

    return y_hi, y_lo


def dd_logk(log_va, vea, gc, T):
    """Compute logk = log(va) - Ea/(gc*T) in double-double precision.

    All inputs are float64. Returns (logk_hi, logk_lo) with ~32-digit precision.
    """
    # log(va) in dd
    lva_hi, lva_lo = dd_log(jnp.exp(log_va))  # va = exp(log_va)

    # Ea/(gc*T) in dd via two_product for gc*T, then dd_div
    gcT_hi, gcT_lo = two_product(gc, T)
    # vea / (gc*T) in dd
    ea_rt_hi, ea_rt_lo = dd_div(vea, jnp.zeros_like(vea), gcT_hi, gcT_lo)

    # logk = log(va) - Ea/(gc*T) in dd
    logk_hi, logk_lo = dd_add(lva_hi, lva_lo, -ea_rt_hi, -ea_rt_lo)
    return logk_hi, logk_lo


def dd_from_float(x):
    """Convert float64 to double-double."""
    return x, jnp.zeros_like(x)


def dd_to_float(hi, lo):
    """Convert double-double to float64 (loses precision)."""
    return hi + lo


# ═══════════════════════════════════════════════════════
# Double-double power: x^n for integer n
# ═══════════════════════════════════════════════════════

def dd_pow_int(x_hi, x_lo, n):
    """(x_hi + x_lo)^n for non-negative integer n.

    Uses repeated squaring. n must be a concrete Python int.
    """
    if n == 0:
        return jnp.ones_like(x_hi), jnp.zeros_like(x_hi)
    if n == 1:
        return x_hi, x_lo

    r_hi, r_lo = jnp.ones_like(x_hi), jnp.zeros_like(x_hi)
    b_hi, b_lo = x_hi, x_lo
    m = int(n)
    while m > 0:
        if m % 2 == 1:
            r_hi, r_lo = dd_mul(r_hi, r_lo, b_hi, b_lo)
        b_hi, b_lo = dd_mul(b_hi, b_lo, b_hi, b_lo)
        m //= 2
    return r_hi, r_lo


# ═══════════════════════════════════════════════════════
# Double-double dot product
# ═══════════════════════════════════════════════════════

def dd_dot(a_hi, a_lo, b_hi, b_lo):
    """Dot product of two dd vectors: sum(a*b) in double-double.

    Uses lax.scan for JIT compatibility.
    """
    from jax.lax import scan

    def body(carry, i):
        s_hi, s_lo = carry
        p_hi, p_lo = dd_mul(a_hi[i], a_lo[i], b_hi[i], b_lo[i])
        s_hi, s_lo = dd_add(s_hi, s_lo, p_hi, p_lo)
        return (s_hi, s_lo), None

    p0_hi, p0_lo = dd_mul(a_hi[0], a_lo[0], b_hi[0], b_lo[0])
    (s_hi, s_lo), _ = scan(body, (p0_hi, p0_lo), jnp.arange(1, len(a_hi)))
    return s_hi, s_lo


def dd_matvec(M, r_hi, r_lo):
    """Matrix-vector product M @ r in double-double.

    M is a standard float64 matrix (integer stoichiometry).
    r is a double-double vector (hi, lo).
    """
    from jax import vmap
    M_hi = M
    M_lo = jnp.zeros_like(M)
    return vmap(lambda row_hi, row_lo: dd_dot(row_hi, row_lo, r_hi, r_lo))(M_hi, M_lo)


# ═══════════════════════════════════════════════════════
# Double-double analytical Jacobian dr/dx
# ═══════════════════════════════════════════════════════

def dd_analytical_dr_dx(mkm, mparams, x_hi, x_lo, T, logk_hi=None, logk_lo=None):
    """Analytical dr/dx in double-double precision.

    For power-law kinetics r_j = k_j * prod(x_i^nu_ij):
        dr_j/dx_i = r_j * nu_ij / x_i

    All operations in dd. Returns (dr_dx_hi, dr_dx_lo) of shape
    (n_species, n_rxn).

    Args:
        mkm: pssh model instance (needs mkm.M, mkm.nobs)
        mparams: [logk] model parameters
        x_hi: (n_species,) state vector hi part (gas pressures + surface coverages)
        x_lo: (n_species,) state vector lo part
        T: temperature (passed to dd_rates for API compat)

    Returns:
        (dr_dx_hi, dr_dx_lo): each (n_species, n_rxn) — the Jacobian dr/dx
        (r_hi, r_lo): each (n_rxn,) — the rate vector
    """
    from circx.mkm.pssh_dd import dd_rates

    nobs = mkm.nobs
    M = mkm.M
    n_species, n_rxn = M.shape

    # Reactant orders: nu_ij = -M_ij where M_ij < 0 (non-negative integers)
    reactant_orders = -M * (M < 0)  # (n_species, n_rxn), >= 0

    # Compute rates in dd via log-space accumulation
    r_hi, r_lo = dd_rates(mkm, mparams, x_hi[:nobs], x_hi[nobs:], x_lo[nobs:], T,
                          logk_hi=logk_hi, logk_lo=logk_lo)

    # Epsilon floor for near-zero species
    eps = 1e-30

    # Standard path: dr_dx[i,j] = r[j] * nu[i,j] / x[i]
    # Use x_safe to avoid division by zero; we'll blend with epsilon path below.
    x_safe_hi = jnp.where(x_hi > eps, x_hi, 1.0)
    x_safe_lo = jnp.where(x_hi > eps, x_lo, 0.0)

    # Epsilon path: clamp x to eps for species near zero
    x_eps_hi = jnp.maximum(x_hi, eps)
    x_eps_lo = jnp.where(x_hi > eps, x_lo, 0.0)

    # Compute rates at x_eps for the epsilon path
    r_eps_hi, r_eps_lo = dd_rates(mkm, mparams, x_eps_hi[:nobs],
                                  x_eps_hi[nobs:], x_eps_lo[nobs:], T,
                                  logk_hi=logk_hi, logk_lo=logk_lo)

    # Build dr_dx via vectorized dd ops over (i, j) grid.
    # For each (i, j): result = r[j] * nu[i,j] / x[i]
    #
    # Standard: dd_mul(r[j], nu[i,j]) then dd_div by x_safe[i]
    # Epsilon:  dd_mul(r_eps[j], nu[i,j]) then dd_div by x_eps[i]
    #
    # We compute both paths and blend with jnp.where.

    # Broadcast r to (n_species, n_rxn): r[j] for each row i
    r_hi_bcast = jnp.broadcast_to(r_hi[None, :], (n_species, n_rxn))
    r_lo_bcast = jnp.broadcast_to(r_lo[None, :], (n_species, n_rxn))
    r_eps_hi_bcast = jnp.broadcast_to(r_eps_hi[None, :], (n_species, n_rxn))
    r_eps_lo_bcast = jnp.broadcast_to(r_eps_lo[None, :], (n_species, n_rxn))

    # nu is integer-valued float64 (exact), lo = 0
    nu_hi = reactant_orders  # (n_species, n_rxn)

    # Standard path: r[j] * nu[i,j] / x_safe[i]
    # Step 1: r * nu in dd
    std_num_hi, std_num_lo = dd_mul(r_hi_bcast, r_lo_bcast, nu_hi, jnp.zeros_like(nu_hi))
    # Step 2: divide by x_safe[i] (broadcast x to columns)
    x_safe_hi_col = x_safe_hi[:, None]  # (n_species, 1)
    x_safe_lo_col = x_safe_lo[:, None]
    std_hi, std_lo = dd_div(std_num_hi, std_num_lo,
                            jnp.broadcast_to(x_safe_hi_col, (n_species, n_rxn)),
                            jnp.broadcast_to(x_safe_lo_col, (n_species, n_rxn)))

    # Epsilon path: r_eps[j] * nu[i,j] / x_eps[i]
    eps_num_hi, eps_num_lo = dd_mul(r_eps_hi_bcast, r_eps_lo_bcast, nu_hi, jnp.zeros_like(nu_hi))
    x_eps_hi_col = x_eps_hi[:, None]
    x_eps_lo_col = x_eps_lo[:, None]
    eps_dr_hi, eps_dr_lo = dd_div(eps_num_hi, eps_num_lo,
                                  jnp.broadcast_to(x_eps_hi_col, (n_species, n_rxn)),
                                  jnp.broadcast_to(x_eps_lo_col, (n_species, n_rxn)))

    # Blend: use epsilon path where x_hi < eps
    x_is_zero = (x_hi < eps)[:, None]  # (n_species, 1)
    dr_dx_hi = jnp.where(x_is_zero, eps_dr_hi, std_hi)
    dr_dx_lo = jnp.where(x_is_zero, eps_dr_lo, std_lo)

    return (dr_dx_hi, dr_dx_lo), (r_hi, r_lo)


def dd_pssh_jacobian(mkm, mparams, x_hi, x_lo, T):
    """PSSH Jacobian A @ dr/dx in dd precision.

    Computes the full Jacobian of the PSSH constraint with respect to
    all species, then extracts the surface block for Newton iteration.

    Args:
        mkm: pssh model instance (needs mkm.A, mkm.B, mkm.M, mkm.nobs)
        mparams: [logk] model parameters
        x_hi: (n_species,) state vector hi part
        x_lo: (n_species,) state vector lo part
        T: temperature

    Returns:
        (jacA_hi, jacA_lo): each (n_A, n_species) — A @ (dr/dx)^T in dd
        (jacB_hi, jacB_lo): each (n_B, n_species) — B @ (dr/dx)^T in dd
        (resA_hi, resA_lo): each (n_A,) — A @ r in dd
        (resB_hi, resB_lo): each (n_B,) — B @ r in dd
    """
    from jax import vmap

    A = mkm.A
    B = mkm.B

    # Get dr/dx and rates in dd
    (dr_dx_hi, dr_dx_lo), (r_hi, r_lo) = dd_analytical_dr_dx(
        mkm, mparams, x_hi, x_lo, T)

    # Residuals: A @ r and B @ r in dd
    resA_hi, resA_lo = dd_matvec(A, r_hi, r_lo)
    resB_hi, resB_lo = dd_matvec(B, r_hi, r_lo)

    # Jacobian: A @ (dr/dx)^T  →  shape (n_A, n_species)
    # dr_dx is (n_species, n_rxn), transposed is (n_rxn, n_species)
    # A is (n_A, n_rxn)
    # Result: (n_A, n_species)
    #
    # A @ (dr/dx)^T = for each column s of dr_dx^T (= row s of dr_dx):
    #   result[:, s] = A @ dr_dx[s, :]    (but this is wrong orientation)
    #
    # Actually: dr_dx^T has shape (n_rxn, n_species).
    # (A @ dr_dx^T)[a, s] = sum_j A[a,j] * dr_dx[s, j]
    #                      = dot(A[a,:], dr_dx[s,:])
    #
    # So for each (a, s): sum over j of A[a,j] * dr_dx[s,j]
    # This is: for each species s, dd_matvec(A, dr_dx[s,:]) gives column s.
    # But dd_matvec computes M @ v, so we need to call it n_species times.
    #
    # More efficient: dd matrix-matrix multiply via vmap over columns.
    # jacA[:, s] = dd_matvec(A, dr_dx[s, :])
    # vmap over s.

    def _matvec_col(col_hi, col_lo):
        """A @ col where col is one column of dr_dx^T (= one row of dr_dx)."""
        return dd_matvec(A, col_hi, col_lo)

    def _matvec_col_B(col_hi, col_lo):
        return dd_matvec(B, col_hi, col_lo)

    # dr_dx is (n_species, n_rxn). vmap over axis 0 gives per-species vectors.
    jacA_hi, jacA_lo = vmap(_matvec_col)(dr_dx_hi, dr_dx_lo)
    # jacA is (n_species, n_A) — transpose to (n_A, n_species)
    jacA_hi = jacA_hi.T
    jacA_lo = jacA_lo.T

    jacB_hi, jacB_lo = vmap(_matvec_col_B)(dr_dx_hi, dr_dx_lo)
    jacB_hi = jacB_hi.T
    jacB_lo = jacB_lo.T

    return ((jacA_hi, jacA_lo), (jacB_hi, jacB_lo),
            (resA_hi, resA_lo), (resB_hi, resB_lo))
