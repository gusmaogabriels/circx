"""Exact RK stage operator without an eligible-path dense stage matrix.

The physical Jacobians remain dense, distinct and differentiable. Direct
local/chain/border blocks feed the existing elimination algorithm; the live
matvec uses every physical coefficient, including off-pattern perturbations.
Only the scalar fallback branch assembles the full stage matrix. Independent
case vmap can lower that conditional to selection and evaluate both branches;
the operator makes no mapped-batch allocation or performance guarantee.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.scipy.linalg as sla

from circx.core.solvers.structured_linear import (
    LocalChainLayout, _cached_lu_solve, _lu_permutations, _safe_factor,
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class StageChainOperator:
    """M[i,a,j,b] = delta[i,j] delta[a,b] - h A[i,j] J[i,a,b].

    Construct with ``create``. The layout describes physical coordinates, not
    stage coordinates. All three numeric leaves are live mathematical inputs.
    Transposition is algebraic (.T), including for complex arrays.
    """
    layout: object
    tableau: object
    step: object
    jacobians: object

    @classmethod
    def create(cls, layout, tableau, step, jacobians):
        if not isinstance(layout, LocalChainLayout):
            raise TypeError('layout must be a LocalChainLayout')
        a, h, js = map(jnp.asarray, (tableau, step, jacobians))
        if js.ndim != 3 or js.shape[1:] != (layout.size, layout.size):
            raise ValueError('jacobians must have shape (stages,n,n)')
        if a.shape != (js.shape[0], js.shape[0]) or not js.shape[0]:
            raise ValueError('tableau must be square with one row per stage')
        if h.ndim != 0:
            raise ValueError('step must be a scalar')
        dtype = jnp.result_type(a, h, js)
        if not jnp.issubdtype(dtype, jnp.inexact):
            raise TypeError('operator requires floating or complex coefficients')
        return cls(layout, a.astype(dtype), h.astype(dtype), js.astype(dtype))

    def tree_flatten(self):
        return (self.tableau, self.step, self.jacobians), self.layout

    @classmethod
    def tree_unflatten(cls, layout, leaves):
        # Unflatten must also accept JAX's abstract/placeholder leaves.
        return cls(layout, *leaves)

    @property
    def stages(self):
        return self.jacobians.shape[0]

    @property
    def size(self):
        return self.stages*self.layout.size

    def matvec(self, rhs, *, transpose=False):
        """Apply the FULL live operator, including undeclared couplings."""
        if not isinstance(transpose, bool):
            raise TypeError('transpose must be a static bool')
        vector = rhs.ndim == 1
        values = rhs[:, None] if vector else rhs
        values = values.reshape(self.stages, self.layout.size, -1)
        if transpose:
            physical = jnp.einsum('iab,iak->ibk', self.jacobians, values)
            coupled = (self.tableau.T@physical.reshape(self.stages, -1)).reshape(values.shape)
        else:
            mixed = (self.tableau@values.reshape(self.stages, -1)).reshape(values.shape)
            coupled = jnp.einsum('iab,ibk->iak', self.jacobians, mixed)
        result = (values-self.step*coupled).reshape(self.size, -1)
        return result[:, 0] if vector else result

    def _block(self, rows, rowmask, cols, colmask):
        """Gather stage entries directly; rows/cols may carry a cell axis."""
        n = self.layout.size
        ri, ci = rows[..., :, None], cols[..., None, :]
        si, sj = ri//n, ci//n
        value = ((ri == ci).astype(self.jacobians.dtype)
                 - self.step*self.tableau[si, sj]*self.jacobians[si, ri % n, ci % n])
        return value*rowmask[..., :, None]*colmask[..., None, :]

    def to_dense(self):
        """Reference/fallback only. Never called by the structured branch."""
        idx = jnp.arange(self.size, dtype=jnp.int32)
        mask = jnp.ones(self.size, dtype=bool)
        return self._block(idx, mask, idx, mask)

    def finite(self):
        """Exact finite-entry gate in n-by-n tiles, without an sn-by-sn buffer.

        Finite inputs alone are insufficient because h*A*J may overflow. Match
        the dense assembly's multiplication order and inspect every stage tile.
        This gate is coefficient-only, independent of a tangent RHS.
        """
        n, s = self.layout.size, self.stages
        identity = jnp.eye(n, dtype=self.jacobians.dtype)
        def check(index, valid):
            i, j = index//s, index % s
            tile = (jnp.where(i == j, identity, jnp.zeros_like(identity))
                    - self.step*self.tableau[i, j]*self.jacobians[i])
            return valid & jnp.all(jnp.isfinite(tile))
        return jax.lax.fori_loop(0, s*s, check, jnp.asarray(True))

    def solve(self, rhs, *, transpose=False):
        return self.solve_with_info(rhs, transpose=transpose)[0]

    def solve_with_info(self, rhs, *, transpose=False):
        """Exact full-operator solve with stopped algorithmic block caches.

        Structure uses exact zeros; any off-pattern physical coefficient takes
        the dense route, even if its stage multiplier happens to be zero. Unsafe
        local, chain or border pivots also fall back without regularization.
        No dense LU/cache is stored outside the fallback branch.
        """
        if not isinstance(transpose, bool):
            raise TypeError('transpose must be a static bool')
        rhs = jnp.asarray(rhs)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.size:
            raise ValueError('rhs must have shape (stages*n,) or (stages*n,k)')
        if not jnp.issubdtype(rhs.dtype, jnp.inexact):
            raise TypeError('rhs requires floating or complex dtype')
        if jnp.result_type(rhs, self.jacobians) != self.jacobians.dtype:
            raise TypeError('rhs would promote the operator dtype')
        rhs = rhs.astype(self.jacobians.dtype)
        # Only the algorithm stops its inputs. custom_linear_solve below owns
        # all coefficient derivatives via self.matvec, never via these caches.
        value = jax.tree_util.tree_map(jax.lax.stop_gradient, self)
        lifted = self.layout.lift_stages(self.stages)
        r, rm = lifted._indices(lifted.retained)
        e, em = lifted._indices(lifted.local)
        border = jnp.asarray(lifted.border, dtype=jnp.int32)
        dtype = self.jacobians.dtype

        def diagonal(indices, mask):
            return (value._block(indices, mask, indices, mask)
                    + jax.vmap(jnp.diag)((~mask).astype(dtype)))

        local_matrix = diagonal(e, em)
        local_lu = jax.vmap(sla.lu_factor)(local_matrix)
        local_permutations = jax.vmap(_lu_permutations)(local_lu)
        re = value._block(r, rm, e, em)
        er = value._block(e, em, r, rm)
        local_map = jax.vmap(_cached_lu_solve)(local_lu, local_permutations, er)
        diag = diagonal(r, rm)-re@local_map
        lower = value._block(r[1:], rm[1:], r[:-1], rm[:-1])
        upper = value._block(r[:-1], rm[:-1], r[1:], rm[1:])
        zero = jnp.zeros_like(diag[:1])
        lowers = jnp.concatenate((zero, lower))

        def eliminate(previous_map, values):
            diagonal_block, low, up = values
            reduced = diagonal_block-low@previous_map
            lu = sla.lu_factor(reduced)
            permutations = _lu_permutations(lu)
            mapped = _cached_lu_solve(lu, permutations, up)
            return mapped, (lu, mapped, _safe_factor(reduced, lu[0]), permutations)

        _, (chain_lu, chain_map, chain_safe, chain_permutations) = jax.lax.scan(
            eliminate, jnp.zeros_like(diag[0]),
            (diag, lowers, jnp.concatenate((upper, zero))))
        if lifted.border:
            bm = jnp.ones(len(lifted.border), dtype=bool)
            border_matrix = value._block(border, bm, border, bm)
            border_lu = sla.lu_factor(border_matrix)
            border_permutations = _lu_permutations(border_lu)
            all_rows = jnp.arange(self.size, dtype=jnp.int32)
            border_columns = value._block(all_rows, jnp.ones(self.size, dtype=bool), border, bm)
        pattern_ok = jnp.all(jnp.where(self.layout._pattern()[None, :, :],
                                      True, value.jacobians == 0))
        safe = (pattern_ok & value.finite()
                & jnp.all(jax.vmap(_safe_factor)(local_matrix, local_lu[0]))
                & jnp.all(chain_safe))
        if lifted.border:
            safe = safe & _safe_factor(border_matrix, border_lu[0])

        def chain_solve(b, transposed):
            if not transposed:
                def forward(prev, values):
                    lu, permutations, low, v = values
                    current = _cached_lu_solve(lu, permutations, v-low@prev)
                    return current, current
                _, offsets = jax.lax.scan(forward, jnp.zeros_like(b[0]),
                    (chain_lu, chain_permutations, lowers, b))
                def backward(nxt, values):
                    mapped, v = values
                    current = v-mapped@nxt
                    return current, current
                return jax.lax.scan(backward, jnp.zeros_like(b[0]),
                    (chain_map, offsets), reverse=True)[1]
            previous_maps = jnp.concatenate((zero, chain_map[:-1]))
            def forward(prev, values):
                mapped, v = values
                current = v-mapped.T@prev
                return current, current
            _, z = jax.lax.scan(forward, jnp.zeros_like(b[0]), (previous_maps, b))
            next_lowers = jnp.concatenate((lower, zero))
            def backward(nxt, values):
                lu, permutations, low, v = values
                current = _cached_lu_solve(lu, permutations, v-low.T@nxt, transpose=True)
                return current, current
            return jax.lax.scan(backward, jnp.zeros_like(b[0]),
                (chain_lu, chain_permutations, next_lowers, z), reverse=True)[1]

        def physical_solve(b, transposed):
            br, be = b[r]*rm[..., None], b[e]*em[..., None]
            local_offset = jax.vmap(lambda lu, p, v: _cached_lu_solve(
                lu, p, v, transpose=transposed))(local_lu, local_permutations, be)
            coupling = er.swapaxes(-1, -2) if transposed else re
            retained = chain_solve(br-coupling@local_offset, transposed)
            if transposed:
                local = jax.vmap(lambda lu, p, v: _cached_lu_solve(
                    lu, p, v, transpose=True))(local_lu, local_permutations,
                                              be-re.swapaxes(-1, -2)@retained)
            else:
                local = local_offset-local_map@retained
            result = jnp.zeros_like(b).at[r].add(retained*rm[..., None])
            return result.at[e].add(local*em[..., None])

        def structured(b, transposed):
            vector = b.ndim == 1
            b = b[:, None] if vector else b
            if not lifted.border:
                result = physical_solve(b, transposed)
            elif transposed:
                result = physical_solve(b, True)
                xb = _cached_lu_solve(border_lu, border_permutations,
                    b[border]-border_columns.T@result, transpose=True)
                result = result.at[border].set(xb)
            else:
                xb = _cached_lu_solve(border_lu, border_permutations, b[border])
                result = physical_solve(b-border_columns@xb, False)
                result = result.at[border].set(xb)
            return result[:, 0] if vector else result

        def dispatch(b, transposed):
            def dense(v):
                # The full stage matrix exists only in this branch. Independent
                # vmap may evaluate both branches; no batch allocation promise.
                matrix = value.to_dense()
                return jnp.linalg.solve(matrix.T if transposed else matrix, v)
            return jax.lax.cond(safe, lambda v: structured(v, transposed), dense, b)

        result = jax.lax.custom_linear_solve(
            lambda v: self.matvec(v, transpose=transpose), rhs,
            solve=lambda _, b: dispatch(b, transpose),
            transpose_solve=lambda _, b: dispatch(b, not transpose))
        return result, dict(structured=safe, pattern_valid=pattern_ok,
                            dense_fallback=~safe)
