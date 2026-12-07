"""Dense linear solves with a guarded scalar and shared-RHS fast path.

Only an unbatched, equal-dtype float32/float64 one-by-one system is eligible.
Zero/subnormal/nonfinite coefficients, nonfinite RHS or potentially overflowing
quotients use the existing dense implementation. The caller still owns root
acceptance, conditioning and any trust-gated derivative semantics.
"""
import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap


def _scalar_eligible(matrix, rhs):
    """Conservative arithmetic eligibility, not a root/trust certificate."""
    coefficient = jax.lax.stop_gradient(matrix[0, 0])
    data = jax.lax.stop_gradient(rhs)
    limits = jnp.finfo(matrix.dtype)
    magnitude = jnp.abs(coefficient)
    quotient_bound = limits.max * jnp.minimum(magnitude, 1.)
    return (jnp.isfinite(coefficient) & (magnitude >= limits.tiny)
            & jnp.all(jnp.isfinite(data))
            & jnp.all(jnp.abs(data) <= quotient_bound))


def _scalar_apply(coefficient, rhs):
    return rhs / coefficient




def _guarded_scalar_apply(matrix, rhs):
    """Scalar arithmetic dispatch, without any derivative customization."""
    return jax.lax.cond(
        _scalar_eligible(matrix, rhs),
        lambda data: _scalar_apply(data[0][0, 0], data[1]),
        lambda data: jnp.linalg.solve(*data),
        (matrix, rhs))


@custom_vmap
def _batch_aware_scalar_apply(matrix, rhs):
    """Algorithm-only batching; custom_linear_solve owns all derivatives.

    matrix is an explicit argument so mapped coefficients cannot become
    unsupported mapped closed-over constants in custom_vmap's rule.
    """
    return _guarded_scalar_apply(matrix, rhs)


@_batch_aware_scalar_apply.def_vmap
def _batch_aware_scalar_apply_rule(axis_size, in_batched, matrix, rhs):
    del axis_size
    matrix_batched, rhs_batched = in_batched
    if not matrix_batched:
        if not rhs_batched:
            return _guarded_scalar_apply(matrix, rhs), False
        # custom_vmap puts the mapped axis first. For this static 1x1 API,
        # every remaining axis is either the singleton equation or RHS columns.
        # One unsafe RHS sends the whole block through unchanged dense solve.
        shape = rhs.shape
        columns = rhs.reshape((1, -1))
        result = _guarded_scalar_apply(matrix, columns)
        return result.reshape(shape), True
    # Preserve the per-lane algorithm for varying coefficients. It may retain
    # both branches after batching; no mapped-matrix speed claim is made.
    result = jax.vmap(_guarded_scalar_apply,
                      in_axes=(0, 0 if rhs_batched else None))(matrix, rhs)
    return result, True


def dense_solve(matrix, rhs):
    """Use scalar substitution when safe; retain dense semantics elsewhere."""
    matrix, rhs = jnp.asarray(matrix), jnp.asarray(rhs)
    if (matrix.shape != (1, 1) or rhs.ndim not in (1, 2)
            or rhs.shape[0] != 1 or matrix.dtype != rhs.dtype
            or matrix.dtype not in (jnp.dtype('float32'), jnp.dtype('float64'))):
        return jnp.linalg.solve(matrix, rhs)
    algorithm_matrix = jax.lax.stop_gradient(matrix)

    def apply(_, value):
        # Algorithmic eligibility may depend on its RHS. Keep it INSIDE the
        # custom_linear_solve callback so transposition sees a linear solve,
        # never an outer cond predicate depending on a tangent/cotangent.
        return _batch_aware_scalar_apply(algorithm_matrix, value)

    return jax.lax.custom_linear_solve(
        lambda value: matrix @ value, rhs,
        solve=apply, transpose_solve=apply, symmetric=True)
