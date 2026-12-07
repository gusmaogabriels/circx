"""Compensated arithmetic for higher-precision PSSH evaluation.

Implements error-free transformations (TwoSum, TwoProduct) and
compensated dot product for ~32-digit effective precision using
only float64 operations. Fully JIT-compatible with JAX.

Based on: Ogita, Rump, Oishi (2005) "Accurate Sum and Dot Product"

Usage:
    from circx.mkm.compensated import comp_dot, comp_matvec

    # ~32-digit dot product
    result = comp_dot(a, b)

    # ~32-digit matrix-vector product
    result = comp_matvec(M, r)
"""

import jax.numpy as jnp
from jax import jit
from jax.lax import Precision
from functools import partial


# ═══════════════════════════════════════════════════════
# Error-free transformations (exact in float64)
# ═══════════════════════════════════════════════════════

def two_sum(a, b):
    """Error-free addition: a + b = s + e exactly.

    Knuth (1969). 6 flops. No branch.
    """
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def two_product(a, b):
    """Error-free multiplication: a * b = p + e exactly.

    Uses Veltkamp-Dekker splitting. ~17 flops. No branch.
    """
    p = a * b
    # Split a into high/low parts (27 bits each for float64)
    factor = (1 << 27) + 1.0  # 2^27 + 1
    a_s = factor * a
    a_hi = a_s - (a_s - a)
    a_lo = a - a_hi
    # Split b
    b_s = factor * b
    b_hi = b_s - (b_s - b)
    b_lo = b - b_hi
    # Error term
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


# ═══════════════════════════════════════════════════════
# Compensated dot product (~32 digits)
# ═══════════════════════════════════════════════════════

@partial(jit, static_argnums=())
def comp_dot(a, b):
    """Compensated dot product: sum(a*b) with ~2x float64 precision.

    Uses TwoProduct for each multiplication and TwoSum for accumulation.
    Effective precision: ~32 significant digits (vs 16 for standard).

    Cost: ~10x standard dot product. Fully JIT-compatible.
    """
    # Element-wise products with error tracking
    p, e_prod = two_product(a, b)

    # Compensated summation: accumulate products with error tracking
    from jax.lax import scan

    def body(carry, i):
        s, c = carry
        s_new, e1 = two_sum(s, p[i])
        c_new = c + e1 + e_prod[i]
        return (s_new, c_new), None

    (s_final, c_final), _ = scan(body, (p[0], e_prod[0]), jnp.arange(1, len(a)))

    return s_final + c_final


@partial(jit, static_argnums=())
def comp_matvec(M, r):
    """Compensated matrix-vector product: M @ r with ~32-digit precision.

    Each row dot product uses compensated summation.
    """
    from jax import vmap
    return vmap(lambda row: comp_dot(row, r))(M)


# ═══════════════════════════════════════════════════════
# Compensated PSSH residual
# ═══════════════════════════════════════════════════════

def comp_pssh_residual(mkm, mparams, x_full, theta):
    """Compute PSSH residual M @ r with compensated arithmetic.

    Returns the full production rate vector with ~32-digit precision.
    """
    r = mkm.r(mparams, [x_full, theta])
    return comp_matvec(mkm.M, r)


def comp_gas_tof(mkm, mparams, x_full, theta):
    """Compute gas-phase TOF with compensated dot product.

    Returns TOF for gas species only, with ~32-digit precision.
    """
    r = mkm.r(mparams, [x_full, theta])
    M_gas = mkm.M[:mkm.nobs, :]
    return comp_matvec(M_gas, r)
