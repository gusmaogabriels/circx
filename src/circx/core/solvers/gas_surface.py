"""Exact surface elimination for stage-major, gas-first bed systems."""

from dataclasses import dataclass, field, replace
from numbers import Integral

import jax
import jax.numpy as jnp
import jax.scipy.linalg as sla

from .structured_linear import _cached_lu_solve, _lu_permutations, _safe_factor


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GasSurfaceFactors:
    """Caches for one matrix. The original matrix remains live for AD."""

    layout: object = field(metadata={'static': True})
    matrix: object
    local_lu: object
    permutations: object
    coupling: object
    local_map: object
    gas_lu: object
    dense_lu: object
    pattern_valid: object
    structured: object


@dataclass(frozen=True)
class GasSurfaceLayout:
    """Fully coupled gas coordinates with independent local surface blocks.

    Each stage stores gas by node (1 through nodes-1), followed by surface
    variables by node (0 through nodes-1). Surfaces can couple to gas at their
    own node in either direction. The inlet surface has no evolving gas.
    All stages of each surface are eliminated together. The reduced gas solve
    is dense, so arbitrary gas stencils, including wider upwind rows, work.

    This changes linear algebra only. No physical state is removed from the
    solution. Off-pattern coefficients, unsafe block pivots or a failed
    backward-error check trigger a full pivoted dense solve, which can still
    fail on a singular full matrix. These checks do not certify forward
    accuracy. Check the original
    residual and independently refine trajectories. Independent-case vmap may
    evaluate both structured and dense branches.
    """

    nodes: int
    gases: int
    surfaces: int
    stages: int = 1

    def __post_init__(self):
        for key in ('nodes', 'gases', 'surfaces', 'stages'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(key + ' must be a positive integer')
        if self.nodes < 2:
            raise ValueError('need a prescribed inlet and at least one evolved gas node')

    @property
    def size(self):
        return self.stages * ((self.nodes - 1) * self.gases + self.nodes * self.surfaces)

    def lift_stages(self, stages):
        """Group coupled stages, each in the unmodified physical state order."""
        if isinstance(stages, bool) or not isinstance(stages, Integral) or stages < 1:
            raise ValueError('stages must be a positive integer')
        return replace(self, stages=self.stages * stages)

    def _indices(self):
        idx = jnp.arange(self.size).reshape(self.stages, -1)
        split = (self.nodes - 1) * self.gases

        def by_node(a, count):
            return a.reshape(self.stages, count, -1).swapaxes(0, 1).reshape(count, -1)

        return by_node(idx[:, :split], self.nodes - 1), by_node(idx[:, split:], self.nodes)

    def _pattern(self):
        # Gas rows have no spatial bandwidth restriction.
        cell = jnp.concatenate((jnp.repeat(jnp.arange(1, self.nodes), self.gases),
                                jnp.repeat(jnp.arange(self.nodes), self.surfaces)))
        gas = jnp.arange(cell.size) < (self.nodes - 1) * self.gases
        valid = (cell[:, None] == cell[None, :]) | (gas[:, None] & gas[None, :])
        return jnp.tile(valid, (self.stages, self.stages))

    def factor(self, matrix):
        """Cache local and Schur LU factors, or an exact dense fallback."""
        matrix = jnp.asarray(matrix)
        if matrix.shape != (self.size, self.size):
            raise ValueError('matrix shape does not match gas/surface layout')
        if matrix.dtype not in (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128):
            raise TypeError('expected single or double precision real or complex matrix')
        value = jax.lax.stop_gradient(matrix)
        g, s = self._indices()

        def blocks(rows, cols):
            return value[rows[..., :, None], cols[..., None, :]]

        # In block form [A B; C D], D includes the independent inlet.
        A = blocks(g.ravel(), g.ravel())
        B, C = blocks(g, s[1:]), blocks(s[1:], g)
        D = blocks(s, s)
        pattern = jnp.all(self._pattern() | (value == 0))
        lu = jax.vmap(sla.lu_factor)(D)
        perms = jax.vmap(_lu_permutations)(lu)
        local_safe = jnp.all(jax.vmap(_safe_factor)(D, lu[0]))
        # Even a 1x1 pivot can be tiny relative to its cross couplings.
        scale = jnp.maximum(jnp.max(abs(B), axis=(-2, -1)), jnp.max(abs(C), axis=(-2, -1)))
        pivots = abs(jnp.diagonal(lu[0][1:], axis1=-2, axis2=-1))
        # Bound pivot growth from a local elimination relative to *both*
        # cross blocks. The full residual is independently checked on apply.
        local_safe &= jnp.all(pivots > scale[:, None] / 64.)
        sub = jax.tree.map(lambda x: x[1:], (lu, perms))
        # Avoid dividing by a rejected local pivot even in a batched branch.
        safe_lu = (jnp.where(local_safe, sub[0][0], jnp.eye(D.shape[-1], dtype=D.dtype)),
                   sub[0][1])
        mapped = jax.vmap(_cached_lu_solve)(safe_lu, sub[1], C)
        rows = jnp.arange(g.size).reshape(g.shape)
        reduced = A.at[rows[:, :, None], rows[:, None, :]].add(-(B @ mapped))
        gas_lu = sla.lu_factor(reduced)
        safe = (pattern & local_safe & jnp.all(jnp.isfinite(value))
                & jnp.all(jnp.isfinite(mapped)) & _safe_factor(reduced, gas_lu[0]))
        dense = jax.lax.cond(safe, lambda m: (m, jnp.arange(self.size, dtype=jnp.int32)),
                             sla.lu_factor, value)
        return GasSurfaceFactors(self, matrix, lu, perms, B, mapped, gas_lu, dense, pattern, safe)

    def solve_factored(self, factors, rhs, *, transpose=False):
        """Solve with reusable factors. Transpose is algebraic, without conjugation."""
        return self.solve_factored_with_info(factors, rhs, transpose=transpose)[0]

    def solve_factored_with_info(self, factors, rhs, *, transpose=False):
        """Report the actual solve route, including numerical fallback."""
        if not isinstance(factors, GasSurfaceFactors) or factors.layout != self:
            raise ValueError('factors must belong to this layout')
        if not isinstance(transpose, bool):
            raise TypeError('transpose must be a static bool')
        matrix, rhs = factors.matrix, jnp.asarray(rhs)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.size:
            raise ValueError('rhs must have shape (n,) or (n,k)')
        if not jnp.issubdtype(rhs.dtype, jnp.inexact) or jnp.result_type(matrix, rhs) != matrix.dtype:
            raise TypeError('rhs needs a floating dtype compatible with the factors')
        g, s = self._indices()

        def structured(b, transposed):
            vector = b.ndim == 1
            b = b[:, None] if vector else b
            bg, bs = b[g], b[s]
            B, E = factors.coupling, factors.local_map

            def surface_solve(r):
                apply = lambda lu, perm, y: _cached_lu_solve(lu, perm, y, transpose=transposed)
                return jax.vmap(apply)(factors.local_lu, factors.permutations, r)

            # E = D^{-1} C on interior nodes. For the transpose the
            # eliminated right-hand side is b_g - E.T b_s.
            if transposed:
                gas = bg - E.swapaxes(-1, -2) @ bs[1:]
            else:
                offset = surface_solve(bs)
                gas = bg - B @ offset[1:]
            x = sla.lu_solve(factors.gas_lu, gas.reshape(g.size, -1),
                             trans=int(transposed)).reshape(bg.shape)
            if transposed:
                z = surface_solve(bs.at[1:].add(-(B.swapaxes(-1, -2) @ x)))
            else:
                z = offset.at[1:].add(-(E @ x))
            out = jnp.zeros_like(b).at[g].set(x).at[s].set(z)
            return out[:, 0] if vector else out

        def dispatch(b, transposed):
            def checked(r):
                x = structured(r, transposed)
                # Check the full unmodified operator, including the inlet.
                # A locally safe pivot does not preclude cancellation or
                # overflow for a particular RHS. Retry with full pivoted LU.
                a = matrix.T if transposed else matrix
                error = abs(a @ x - r)
                scale = abs(a) @ abs(x) + abs(r)
                tol = 8 * max(self.size, 8) * jnp.finfo(matrix.dtype).eps
                valid = (jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(scale))
                         & jnp.all(error <= tol * scale))
                result = jax.lax.cond(valid, lambda _: x,
                    lambda v: sla.lu_solve(sla.lu_factor(v), r, trans=int(transposed)), matrix)
                return result, valid

            def dense(r):
                return sla.lu_solve(factors.dense_lu, r, trans=int(transposed)), jnp.bool_(False)

            return jax.lax.cond(factors.structured, checked, dense, b)

        # Differentiate the complete original equation, including entries
        # whose primal value is zero outside the optimized pattern.
        op = matrix.T if transpose else matrix
        result, used = jax.lax.custom_linear_solve(
            lambda x: op @ x, rhs.astype(matrix.dtype),
            solve=lambda _, b: dispatch(b, transpose),
            transpose_solve=lambda _, b: dispatch(b, not transpose), has_aux=True)
        return result, dict(structured=used, pattern_valid=factors.pattern_valid,
                            dense_fallback=~used)

    def solve_with_info(self, matrix, rhs, *, transpose=False):
        """Solve vector or matrix RHS and report exact structure and pivot checks."""
        matrix, rhs = jnp.asarray(matrix), jnp.asarray(rhs)
        if not all(jnp.issubdtype(v.dtype, jnp.inexact) for v in (matrix, rhs)):
            raise TypeError('matrix and rhs require floating dtypes')
        factors = self.factor(matrix.astype(jnp.result_type(matrix, rhs)))
        return self.solve_factored_with_info(factors, rhs, transpose=transpose)

    def solve(self, matrix, rhs, *, transpose=False):
        """Solve with implicit JVP/VJP through the original matrix."""
        return self.solve_with_info(matrix, rhs, transpose=transpose)[0]
