"""Numerical coordinates for dense backward-Euler corrections and their transposes."""
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import lu_factor, lu_solve


def scaling_policy(value, seed, elimination):
    if value is None:
        return None
    if isinstance(value, str):
        if value != "auto":
            raise ValueError("scaling must be None, 'auto' or (state, row)")
        return "auto" if elimination is None else None
    if elimination is not None:
        raise ValueError("explicit scales require the coupled solver")
    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError("expected (state, row) scales")
    out = []
    for scale in value:
        a = np.asarray(scale)
        if a.dtype.kind not in "fiu" or a.shape not in ((), seed.shape):
            raise ValueError("supply real scalars or full state and row vectors")
        a = np.broadcast_to(a.astype(seed.dtype), seed.shape)
        if not np.all(np.isfinite(a) & (a >= np.finfo(seed.dtype).tiny)):
            raise ValueError("explicit scales must be normal, finite and positive")
        out.append(jnp.asarray(a))
    return tuple(out)


def _safe(a):
    return jnp.all(jnp.isfinite(a) & (jnp.abs(a) >= jnp.finfo(a.dtype).tiny))


def _mappable(a, b):
    return jnp.all(((a == 0) & (b == 0)) |
                    ((a != 0) & jnp.isfinite(b) & (abs(b) >= jnp.finfo(b.dtype).tiny)))


def references(matrix, bounds, policy):
    # The powers of two are numerical coordinates, not modified tolerances.
    if isinstance(policy, str):
        one = jnp.ones_like(bounds)
        row = jnp.ldexp(one, jnp.frexp(bounds)[1]-1)
        peak = jnp.max(abs(matrix / row[:, None]), axis=0)
        state = jnp.ldexp(one, 1-jnp.frexp(peak)[1])
        # Equilibrate the row maxima after the column change. A pure
        # differential pivot of one should not be made tiny by another
        # row's tighter physical tolerance.
        row_max = jnp.max(abs(matrix * state[None, :]), axis=1)
        mantissa, exponent = jnp.frexp(row_max)
        row = jnp.ldexp(one, exponent - (mantissa == 0.5).astype(exponent.dtype))
        usable = _safe(peak) & _safe(bounds) & _safe(row_max)
        # A common power of two leaves M unchanged. Center the row range
        # so an overall change of the budgets cannot consume RHS headroom.
        exponents = jnp.frexp(row)[1] - 1
        shift = -(jnp.min(exponents) + jnp.max(exponents)) // 2
        state = jnp.ldexp(state, shift)
        row = jnp.ldexp(row, shift)
        # Independent blocks may inherit huge, unrelated tolerances despite
        # a benign operator. Do not introduce more exponent spread in either
        # diagonal than in the nonzero coefficients (plus dyadic rounding).
        powers = jnp.frexp(abs(matrix))[1]
        limit = jnp.finfo(matrix.dtype).maxexp + 1
        hi = jnp.max(jnp.where(matrix != 0, powers, -limit))
        lo = jnp.min(jnp.where(matrix != 0, powers, limit))
        usable &= ((jnp.ptp(exponents) <= hi - lo + 1)
                   & (jnp.ptp(jnp.frexp(state)[1]) <= hi - lo + 1))
    else:
        state, row = policy
        usable = jnp.array(True)
    normalized = (matrix / row[:, None]) * state[None, :]
    usable &= _safe(state) & _safe(row) & _mappable(matrix, normalized)
    return state, row, normalized, usable


def checked_factors(A, bounds, policy):
    # One operator selected entirely from primal coefficients. Test the
    # factors on a complete basis without applying a dense inverse to data.
    state, row, M, usable = references(A, bounds, policy)
    identity = jnp.eye(A.shape[0], dtype=A.dtype)
    factors = lu_factor(M)
    tol = 8 * (A.shape[0] + 1) * jnp.finfo(A.dtype).eps

    def verifies(P, Q):
        residual = P @ Q - identity
        magnitude = abs(P) @ abs(Q) + identity
        # A tiny backward error can hide loss of an entire direction.
        # Reject a normalized operator vulnerable to a roundoff-size
        # normwise perturbation and require a small absolute identity defect.
        def norm(X):
            return jnp.max(jnp.sum(abs(X), axis=1))

        return (jnp.all(jnp.isfinite(magnitude) & (abs(residual) <= tol * magnitude))
                & (norm(residual) <= jnp.sqrt(tol))
                & (tol * norm(P) * norm(Q) < 1))

    usable &= verifies(M, lu_solve(factors, identity))
    usable &= verifies(M.T, lu_solve(factors, identity, trans=1))
    return (state, row, factors), usable


def _balanced_solve(matrix, rhs, bounds, policy):
    A, tol = jax.lax.stop_gradient((matrix, bounds))
    (state, row, factors), usable = checked_factors(A, tol, policy)

    def solve(_, b):
        return jax.lax.cond(
            usable, lambda: state * lu_solve(factors, b / row),
            lambda: jnp.linalg.solve(A, b))

    def transpose(_, b):
        return jax.lax.cond(
            usable, lambda: lu_solve(factors, state * b, trans=1) / row,
            lambda: lu_solve(lu_factor(A), b, trans=1))

    return jax.lax.custom_linear_solve(lambda z: matrix @ z, rhs, solve, transpose)


def _raw_range(matrix):
    """Cheap magnitude screen only. It cannot establish numerical rank."""
    a = abs(matrix)
    rows = jnp.max(a, axis=1)
    columns = jnp.max(a, axis=0)
    smallest = jnp.minimum(jnp.min(rows), jnp.min(columns))
    largest = jnp.max(rows)
    limits = jnp.finfo(matrix.dtype)
    # Reserve half the exponent range for products. Use at most a quarter
    # of the precision bits for the spread of row and column maxima.
    return ((smallest >= limits.tiny ** 0.5)
            & (largest <= limits.max ** 0.5)
            & (smallest >= largest * limits.eps ** 0.25))


def linear(matrix, rhs, bounds, policy):
    if isinstance(policy, str):
        # Freeze only the dispatch. Both solves retain the live matrix for AD.
        return jax.lax.cond(
            _raw_range(jax.lax.stop_gradient(matrix)),
            lambda: jnp.linalg.solve(matrix, rhs),
            lambda: _balanced_solve(matrix, rhs, bounds, policy))
    return _balanced_solve(matrix, rhs, bounds, policy)
