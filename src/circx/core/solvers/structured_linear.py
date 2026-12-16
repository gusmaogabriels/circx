"""Exact local elimination for a chain of coupled blocks and an upper border.

This is a linear algebra backend, not a physical quasi-steady reduction. Every
variable is reconstructed. The complete supplied matrix defines derivatives,
including perturbations that leave the declared sparsity pattern. Unsupported
structure or unsafe block pivots use a full dense solve without regularization.
"""
from dataclasses import dataclass
from numbers import Integral

import jax
import jax.numpy as jnp
import jax.scipy.linalg as sla


_SMALL_LU_WIDTH = 8


def _lu_permutations(lu_and_piv):
    """Cache the two row gathers once; large blocks retain generic LU solves."""
    lu, pivots = lu_and_piv
    width = lu.shape[-1]
    if width > _SMALL_LU_WIDTH:
        return None
    permutation = jax.lax.linalg.lu_pivots_to_permutation(pivots, width)
    inverse = jnp.zeros_like(permutation).at[permutation].set(
        jnp.arange(width, dtype=permutation.dtype))
    return permutation, inverse


def _cached_lu_solve(lu_and_piv, permutations, rhs, *, transpose=False):
    """Apply pivoted LU, inlining substitution only for width at most eight.

    This private helper accepts one block and vector or matrix RHS. Batch it
    with vmap. With P M = L U, the forward gather is P b and the algebraic
    transpose's final gather is P.T. No inverse matrix, pivot reconstruction or
    sorting occurs in the small-block apply. Larger blocks retain lu_solve.
    """
    lu, _ = lu_and_piv
    width = lu.shape[-1]
    if width > _SMALL_LU_WIDTH:
        return sla.lu_solve(lu_and_piv, rhs, trans=1 if transpose else 0)
    if width == 0:
        return rhs
    permutation, inverse = permutations
    if not transpose:
        permuted = rhs[permutation]
        lower = []
        for i in range(width):
            value = permuted[i]
            for j in range(i):
                value = value-lu[i, j]*lower[j]
            lower.append(value)
        upper = [None]*width
        for i in range(width-1, -1, -1):
            value = lower[i]
            for j in range(i+1, width):
                value = value-lu[i, j]*upper[j]
            upper[i] = value/lu[i, i]
        return jnp.stack(upper)
    upper = []
    for i in range(width):
        value = rhs[i]
        for j in range(i):
            value = value-lu[j, i]*upper[j]
        upper.append(value/lu[i, i])
    lower = [None]*width
    for i in range(width-1, -1, -1):
        value = upper[i]
        for j in range(i+1, width):
            value = value-lu[j, i]*lower[j]
        lower[i] = value
    return jnp.stack(lower)[inverse]


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class LocalChainFactors:
    """Reusable factors returned by :meth:`LocalChainLayout.factor`.

    ``matrix`` is the original differentiable operator. The remaining numeric
    leaves are algorithmic caches, not a replacement differentiable operator.
    Keep this entire PyTree when differentiating through a factored solve; do
    not stop gradients through ``matrix``. The layout is static PyTree data.
    """
    layout: object
    matrix: object
    local_lu: object
    local_map: object
    re: object
    er: object
    chain_lu: object
    chain_map: object
    lower: object
    border_lu: object
    dense_lu: object
    structured: object
    pattern_valid: object
    local_permutations: object
    chain_permutations: object
    border_permutations: object

    def tree_flatten(self):
        return (self.matrix, self.local_lu, self.local_map, self.re, self.er,
                self.chain_lu, self.chain_map, self.lower, self.border_lu,
                self.dense_lu, self.structured, self.pattern_valid,
                self.local_permutations, self.chain_permutations,
                self.border_permutations), self.layout

    @classmethod
    def tree_unflatten(cls, layout, children):
        return cls(layout, *children)


@dataclass(frozen=True)
class LocalChainLayout:
    """Static coordinate partition of a nonsymmetric linear system.

    ``retained[i]`` may couple to retained groups i-1, i, i+1. ``local[i]``
    couples only within its own cell. All physical rows may couple to ``border``;
    border rows may couple only to border columns. Groups may be empty/ragged,
    but together must partition range(n). At least one retained and one local
    coordinate are required. Padding is internal and never changes the system.

    This layout is opt-in. A runtime check requires exact zeros outside the
    pattern; no numerical threshold silently discards a coupling. The pivot
    screen is conservative, not a condition-number or forward-error guarantee.
    Callers must validate residuals and independently assess solution accuracy.
    The reusable ``factor``/``solve_factored`` API supports real and complex
    floating matrices. The legacy ``solve``/``solve_with_info`` API remains real.
    """
    retained: tuple
    local: tuple
    border: tuple = ()

    def __post_init__(self):
        if (not isinstance(self.retained, tuple) or not isinstance(self.local, tuple)
                or not self.retained or len(self.retained) != len(self.local)
                or not isinstance(self.border, tuple)
                or any(not isinstance(g, tuple) for g in self.retained+self.local)):
            raise TypeError('layout requires equally sized tuples of coordinate tuples')
        flat = tuple(i for g in self.retained+self.local for i in g)+self.border
        if (not flat or any(isinstance(i, bool) or not isinstance(i, Integral) for i in flat)
                or sorted(flat) != list(range(len(flat)))):
            raise ValueError('layout must partition range(n) exactly once')
        if not any(self.retained) or not any(self.local):
            raise ValueError('layout requires nonempty retained and local coordinates')

    @property
    def size(self):
        return sum(map(len, self.retained+self.local))+len(self.border)

    def lift_stages(self, stages):
        """Lift physical coordinates to stage-major coupled RK coordinates."""
        if isinstance(stages, bool) or not isinstance(stages, Integral) or stages < 1:
            raise ValueError('stages must be a positive integer')
        def lift(group):
            return tuple(s*self.size+i for s in range(stages) for i in group)
        return LocalChainLayout(tuple(map(lift, self.retained)),
                                tuple(map(lift, self.local)), lift(self.border))

    def _indices(self, groups):
        width = max(map(len, groups))
        padded = tuple(g + (0,) * (width - len(g)) for g in groups)
        lengths = jnp.asarray(tuple(map(len, groups)), dtype=jnp.int32)
        return jnp.asarray(padded, dtype=jnp.int32), jnp.arange(width) < lengths[:, None]

    def _pattern(self):
        # Static layout metadata. Form the dense mask with broadcast comparisons.
        owner = [-1] * self.size
        retained = [False] * self.size
        for i, (shared, private) in enumerate(zip(self.retained, self.local)):
            for index in shared + private:
                owner[index] = i
            for index in shared:
                retained[index] = True
        cell = jnp.asarray(owner, dtype=jnp.int32)
        keep = jnp.asarray(retained)
        distance = jnp.abs(cell[:, None] - cell[None, :])
        return ((distance == 0) | (cell[None, :] == -1)
                | ((distance == 1) & keep[:, None] & keep[None, :]))

    def factor(self, matrix):
        """Factor a real or complex matrix once for repeated linear solves.

        The structure and pivot checks are the same as ``solve_with_info``.
        Local/chain/border factors are cached. Only an ineligible matrix causes
        a full dense LU factorization; ``solve_factored`` never refactors.
        Blocks of width at most eight cache both row permutations and use
        inline pivoted-LU substitution. Larger blocks use the generic LU solve.

        Factorization caches have stopped gradients, but the full original
        matrix remains a differentiable leaf. ``solve_factored`` differentiates
        the exact linear equation through that full matrix, including every
        off-pattern coefficient. Caches must be rebuilt when the matrix changes.
        """
        matrix = jnp.asarray(matrix)
        if matrix.shape != (self.size, self.size):
            raise ValueError('matrix shape does not match layout')
        if not jnp.issubdtype(matrix.dtype, jnp.inexact):
            raise TypeError('matrix must have a real floating or complex floating dtype')
        # Do not differentiate the elimination algorithm or eligibility choice.
        # The implicit derivative is supplied from the untouched full matrix.
        value = jax.lax.stop_gradient(matrix)
        dtype = value.dtype
        r, rm = self._indices(self.retained)
        e, em = self._indices(self.local)
        border = jnp.asarray(self.border, dtype=jnp.int32)

        def block(rows, rowmask, cols, colmask):
            return (value[rows[..., :, None], cols[..., None, :]]
                    * rowmask[..., :, None] * colmask[..., None, :])

        def diagonal(indices, mask):
            return (block(indices, mask, indices, mask)
                    + jax.vmap(jnp.diag)((~mask).astype(dtype)))

        local_matrix = diagonal(e, em)
        local_lu = jax.vmap(sla.lu_factor)(local_matrix)
        local_permutations = jax.vmap(_lu_permutations)(local_lu)
        re, er = block(r, rm, e, em), block(e, em, r, rm)
        local_map = jax.vmap(_cached_lu_solve)(local_lu, local_permutations, er)
        diag = diagonal(r, rm)-re@local_map
        lower = block(r[1:], rm[1:], r[:-1], rm[:-1])
        upper = block(r[:-1], rm[:-1], r[1:], rm[1:])
        zero = jnp.zeros_like(diag[:1])

        def eliminate(previous_map, values):
            diagonal_block, low, up = values
            reduced = diagonal_block-low@previous_map
            lu = sla.lu_factor(reduced)
            permutations = _lu_permutations(lu)
            mapped = _cached_lu_solve(lu, permutations, up)
            return mapped, (lu, mapped, _safe_factor(reduced, lu[0]), permutations)

        _, (chain_lu, chain_map, chain_safe, chain_permutations) = jax.lax.scan(
            eliminate, jnp.zeros_like(diag[0]),
            (diag, jnp.concatenate((zero, lower)), jnp.concatenate((upper, zero))))
        border_matrix = value[border[:, None], border[None, :]]
        border_lu = sla.lu_factor(border_matrix) if self.border else None
        border_permutations = _lu_permutations(border_lu) if self.border else None
        pattern_ok = jnp.all(jnp.where(self._pattern(), True, value == 0))
        safe = (pattern_ok & jnp.all(jnp.isfinite(value))
                & jnp.all(jax.vmap(_safe_factor)(local_matrix, local_lu[0]))
                & jnp.all(chain_safe))
        if self.border:
            safe = safe & _safe_factor(border_matrix, border_lu[0])
        # The eligible branch returns the existing matrix as unused cache data,
        # without a dense factorization. Both branches need identical PyTree
        # shapes for traced, data-dependent eligibility; buffer reuse is up to
        # the compiler and is not a memory/performance guarantee.
        dense_lu = jax.lax.cond(safe,
            lambda m: (m, jnp.arange(self.size, dtype=jnp.int32)),
            sla.lu_factor, value)
        return LocalChainFactors(self, matrix, local_lu, local_map, re, er,
            chain_lu, chain_map, lower, border_lu, dense_lu, safe, pattern_ok,
            local_permutations, chain_permutations, border_permutations)

    def solve_factored(self, factors, rhs, *, transpose=False):
        """Apply cached factors to ``rhs`` without any new factorization.

        ``transpose`` is a static bool. RHS may be ``(n,)`` or ``(n,k)`` and is
        converted to the factor dtype. If combining its dtype with the matrix
        would promote the matrix, factor a matrix of that common dtype first.
        First and higher derivatives use the full supplied matrix, not only the
        cached structure. The same factors implement the implicit transpose.
        For complex matrices ``transpose=True`` solves ``matrix.T`` without
        conjugation, matching JAX's algebraic linear-transpose convention.
        """
        return self.solve_factored_with_info(factors, rhs, transpose=transpose)[0]

    def solve_factored_with_info(self, factors, rhs, *, transpose=False):
        """Apply reusable factors and report structured/fallback eligibility."""
        if not isinstance(factors, LocalChainFactors) or factors.layout != self:
            raise ValueError('factors must belong to this layout')
        if not isinstance(transpose, bool):
            raise TypeError('transpose must be a static bool')
        matrix, rhs = factors.matrix, jnp.asarray(rhs)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.size:
            raise ValueError('rhs must have shape (n,) or (n,k)')
        if not jnp.issubdtype(rhs.dtype, jnp.inexact):
            raise TypeError('rhs must have a real floating or complex floating dtype')
        if jnp.result_type(matrix, rhs) != matrix.dtype:
            raise TypeError('rhs would promote the factor dtype; refactor at the common dtype')
        rhs = rhs.astype(matrix.dtype)
        r, rm = self._indices(self.retained)
        e, em = self._indices(self.local)
        border = jnp.asarray(self.border, dtype=jnp.int32)
        zero = jnp.zeros_like(factors.chain_map[:1])
        lowers = jnp.concatenate((zero, factors.lower))

        def chain_solve(b, transposed):
            if not transposed:
                def forward(prev, values):
                    lu, permutations, low, value = values
                    current = _cached_lu_solve(lu, permutations, value-low@prev)
                    return current, current
                _, offsets = jax.lax.scan(forward, jnp.zeros_like(b[0]),
                    (factors.chain_lu, factors.chain_permutations, lowers, b))
                def backward(nxt, values):
                    mapped, value = values
                    current = value-mapped@nxt
                    return current, current
                return jax.lax.scan(backward, jnp.zeros_like(b[0]),
                    (factors.chain_map, offsets), reverse=True)[1]
            previous_maps = jnp.concatenate((zero, factors.chain_map[:-1]))
            def forward(prev, values):
                mapped, value = values
                current = value-mapped.T@prev
                return current, current
            _, z = jax.lax.scan(forward, jnp.zeros_like(b[0]), (previous_maps, b))
            next_lowers = jnp.concatenate((factors.lower, zero))
            def backward(nxt, values):
                lu, permutations, low, value = values
                current = _cached_lu_solve(lu, permutations, value-low.T@nxt,
                                          transpose=True)
                return current, current
            return jax.lax.scan(backward, jnp.zeros_like(b[0]),
                (factors.chain_lu, factors.chain_permutations, next_lowers, z),
                reverse=True)[1]

        def physical_solve(b, transposed):
            br, be = b[r]*rm[..., None], b[e]*em[..., None]
            local_offset = jax.vmap(lambda lu, p, v: _cached_lu_solve(
                lu, p, v, transpose=transposed))(
                    factors.local_lu, factors.local_permutations, be)
            coupling = factors.er.swapaxes(-1, -2) if transposed else factors.re
            retained = chain_solve(br-coupling@local_offset, transposed)
            if transposed:
                local = jax.vmap(lambda lu, p, v: _cached_lu_solve(
                    lu, p, v, transpose=True))(factors.local_lu,
                    factors.local_permutations, be-factors.re.swapaxes(-1, -2)@retained)
            else:
                local = local_offset-factors.local_map@retained
            result = jnp.zeros_like(b).at[r].add(retained*rm[..., None])
            return result.at[e].add(local*em[..., None])

        def structured(b, transposed):
            vector = b.ndim == 1
            b = b[:, None] if vector else b
            if not self.border:
                result = physical_solve(b, transposed)
            elif transposed:
                result = physical_solve(b, True)
                xb = _cached_lu_solve(factors.border_lu, factors.border_permutations,
                    b[border]-matrix[:, border].T@result, transpose=True)
                result = result.at[border].set(xb)
            else:
                xb = _cached_lu_solve(factors.border_lu, factors.border_permutations,
                                      b[border])
                result = physical_solve(b-matrix[:, border]@xb, False)
                result = result.at[border].set(xb)
            return result[:, 0] if vector else result

        def dispatch(b, transposed):
            return jax.lax.cond(factors.structured,
                lambda v: structured(v, transposed),
                lambda v: sla.lu_solve(factors.dense_lu, v,
                                      trans=1 if transposed else 0), b)

        operator = matrix.T if transpose else matrix
        result = jax.lax.custom_linear_solve(lambda x: operator@x, rhs,
            solve=lambda _, b: dispatch(b, transpose),
            transpose_solve=lambda _, b: dispatch(b, not transpose))
        return result, dict(structured=factors.structured,
            pattern_valid=factors.pattern_valid, dense_fallback=~factors.structured)

    def solve(self, matrix, rhs):
        """Solve vector/matrix RHS with implicit JVP/VJP and shared factors.

        ``solve_with_info`` also reports whether the structured path was eligible.
        The transpose rule reuses the same factors with the correct orientation.
        Neither this method nor a successful solve certifies a trajectory.
        """
        return self.solve_with_info(matrix, rhs)[0]

    def solve_with_info(self, matrix, rhs):
        matrix, rhs = jnp.asarray(matrix), jnp.asarray(rhs)
        if matrix.shape != (self.size, self.size):
            raise ValueError('matrix shape does not match layout')
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.size:
            raise ValueError('rhs must have shape (n,) or (n,k)')
        if not (jnp.issubdtype(matrix.dtype, jnp.floating)
                and jnp.issubdtype(rhs.dtype, jnp.floating)):
            raise TypeError('matrix and rhs must have real floating dtypes')
        dtype = jnp.result_type(matrix, rhs)
        matrix, rhs = matrix.astype(dtype), rhs.astype(dtype)
        r, rm = self._indices(self.retained)
        e, em = self._indices(self.local)
        border = jnp.asarray(self.border, dtype=jnp.int32)

        def block(rows, rowmask, cols, colmask):
            return (matrix[rows[..., :, None], cols[..., None, :]]
                    * rowmask[..., :, None] * colmask[..., None, :])

        def diagonal(indices, mask):
            value = block(indices, mask, indices, mask)
            return value+jax.vmap(jnp.diag)((~mask).astype(dtype))

        local_matrix = diagonal(e, em)
        local_lu = jax.vmap(sla.lu_factor)(local_matrix)
        re = block(r, rm, e, em)
        er = block(e, em, r, rm)
        local_map = jax.vmap(sla.lu_solve)(local_lu, er)
        diag = diagonal(r, rm)-re@local_map
        lower = block(r[1:], rm[1:], r[:-1], rm[:-1])
        upper = block(r[:-1], rm[:-1], r[1:], rm[1:])
        zero = jnp.zeros_like(diag[:1])
        lowers = jnp.concatenate((zero, lower))
        uppers = jnp.concatenate((upper, zero))

        def factor(previous_map, values):
            diagonal_block, low, up = values
            reduced = diagonal_block-low@previous_map
            lu = sla.lu_factor(reduced)
            mapped = sla.lu_solve(lu, up)
            return mapped, (lu, mapped, _safe_factor(reduced, lu[0]))

        _, (chain_lu, chain_map, chain_safe) = jax.lax.scan(
            factor, jnp.zeros_like(diag[0]), (diag, lowers, uppers))
        border_matrix = matrix[border[:, None], border[None, :]]
        border_lu = sla.lu_factor(border_matrix) if self.border else None
        pattern_ok = jnp.all(jnp.where(self._pattern(), True, matrix == 0))
        safe = (pattern_ok & jnp.all(jnp.isfinite(matrix))
                & jnp.all(jax.vmap(_safe_factor)(local_matrix, local_lu[0]))
                & jnp.all(chain_safe))
        if self.border:
            safe = safe & _safe_factor(border_matrix, border_lu[0])

        def chain_solve(b, transpose):
            if not transpose:
                def forward(prev, values):
                    lu, low, value = values
                    current = sla.lu_solve(lu, value-low@prev)
                    return current, current
                _, offsets = jax.lax.scan(forward, jnp.zeros_like(b[0]),
                                         (chain_lu, lowers, b))
                def backward(nxt, values):
                    mapped, value = values
                    current = value-mapped@nxt
                    return current, current
                return jax.lax.scan(backward, jnp.zeros_like(b[0]),
                                    (chain_map, offsets), reverse=True)[1]
            # T = L D U. First solve U.T z=b, then L.T x=D^-T z.
            previous_maps = jnp.concatenate((zero, chain_map[:-1]))
            def forward(prev, values):
                mapped, value = values
                current = value-mapped.T@prev
                return current, current
            _, z = jax.lax.scan(forward, jnp.zeros_like(b[0]), (previous_maps, b))
            next_lowers = jnp.concatenate((lower, zero))
            def backward(nxt, values):
                lu, low, value = values
                current = sla.lu_solve(lu, value-low.T@nxt, trans=1)
                return current, current
            return jax.lax.scan(backward, jnp.zeros_like(b[0]),
                                (chain_lu, next_lowers, z), reverse=True)[1]

        def physical_solve(b, transpose):
            br, be = b[r]*rm[..., None], b[e]*em[..., None]
            trans = 1 if transpose else 0
            local_offset = jax.vmap(lambda lu, v: sla.lu_solve(lu, v, trans=trans))(
                local_lu, be)
            coupling = er.swapaxes(-1, -2) if transpose else re
            retained = chain_solve(br-coupling@local_offset, transpose)
            if transpose:
                local = jax.vmap(lambda lu, v: sla.lu_solve(lu, v, trans=1))(
                    local_lu, be-re.swapaxes(-1, -2)@retained)
            else:
                local = local_offset-local_map@retained
            # Add rather than set because padded coordinates use dummy index 0.
            result = jnp.zeros_like(b).at[r].add(retained*rm[..., None])
            return result.at[e].add(local*em[..., None])

        def structured(b, transpose):
            vector = b.ndim == 1
            b = b[:, None] if vector else b
            if not self.border:
                result = physical_solve(b, transpose)
            elif transpose:
                result = physical_solve(b, True)
                xb = sla.lu_solve(border_lu,
                    b[border]-matrix[:, border].T@result, trans=1)
                result = result.at[border].set(xb)
            else:
                xb = sla.lu_solve(border_lu, b[border])
                result = physical_solve(b-matrix[:, border]@xb, False)
                result = result.at[border].set(xb)
            return result[:, 0] if vector else result

        def dispatch(b, transpose):
            return jax.lax.cond(safe, lambda v: structured(v, transpose),
                lambda v: jnp.linalg.solve(matrix.T if transpose else matrix, v), b)

        # Full matvec is essential: off-pattern perturbations must remain in dA.
        result = jax.lax.custom_linear_solve(lambda x: matrix@x, rhs,
            solve=lambda _, b: dispatch(b, False),
            transpose_solve=lambda _, b: dispatch(b, True))
        return result, dict(structured=safe, pattern_valid=pattern_ok,
                            dense_fallback=~safe)


def _safe_factor(matrix, lu):
    scale = jnp.max(jnp.sum(jnp.abs(matrix), axis=-1))
    threshold = 64*jnp.finfo(matrix.dtype).eps*scale
    return (jnp.all(jnp.isfinite(lu)) & jnp.all(jnp.abs(jnp.diag(lu)) > threshold))
