"""Compile mass-action closures for a fixed chemical partition, outside JIT."""

import jax
import jax.numpy as jnp
import numpy as np

from .._api import _finite_nonnegative
from .compensated import two_sum
from ..core.integration.finite_rate import _Elimination


def _matrix(values, label):
    a = np.array(values, dtype=float, copy=True)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all() or np.any(a != np.round(a)):
        raise ValueError(f"{label} must be a finite integer matrix")
    a.setflags(write=False)
    return a


class RouteMassAction:
    """Elementary mass action with optional site pools and automatic elimination.

    Supply signed unit-basis stoichiometry in independent species coordinates.
    Each row of pools counts occupied sites. Free sites are capacities - pools @ y.
    coefficients(t, parameters) returns two vectors in reaction order, including
    any external activities. A species on both sides of a step cannot be inferred
    from net stoichiometry. Use ordinary directional callbacks for those laws.
    """

    def __init__(self, stoichiometry, coefficients, *, pools=None, capacities=None):
        self.matrix = _matrix(stoichiometry, "stoichiometry")
        n, _ = self.matrix.shape
        if not callable(coefficients):
            raise TypeError("coefficients must be callable")
        self.coefficients = coefficients
        if (pools is None) != (capacities is None):
            raise ValueError("supply pools and capacities together")
        self.pools = np.empty((0, n)) if pools is None else _matrix(pools, "pools")
        self.capacities = np.array([] if capacities is None else capacities, dtype=float, copy=True)
        self.capacities.setflags(write=False)
        if (
            self.pools.shape[1] != n
            or np.any(self.pools < 0)
            or self.capacities.shape != (len(self.pools),)
            or not np.all(np.isfinite(self.capacities) & (self.capacities > 0))
        ):
            raise ValueError("expected nonnegative site counts and one positive capacity per pool")
        self._change = np.vstack((self.matrix, -self.pools @ self.matrix))
        if np.any(abs(self._change) > 2):
            raise ValueError("this compiler supports orders up to two per species")
        self._orders = np.stack((np.maximum(-self._change, 0), np.maximum(self._change, 0)))
        # Sparse monomials, padded by the constant activity 1. Repeated
        # indices handle quadratic factors without differentiating powers at 0.
        width = int(self._orders.sum(axis=1).max())
        factors = np.full((2, self.matrix.shape[1], width), len(self._change), dtype=int)
        for i, j in np.ndindex(factors.shape[:2]):
            terms = np.repeat(np.arange(len(self._change)), self._orders[i, :, j].astype(int))
            factors[i, j, : len(terms)] = terms
        self._factors = factors
        # Integer site counts are sums of powers of two. Multiplying by
        # each power separately preserves low bits even for e.g. 3*y.
        self._site_terms = []
        for row in self.pools:
            terms = []
            for i in np.flatnonzero(row):
                count = int(row[i])
                while count:
                    power = count & -count
                    terms.append((i, float(power)))
                    count -= power
            self._site_terms.append(terms)

    def _sites(self, y):
        capacities = jnp.asarray(self.capacities, y.dtype)
        if not self._site_terms:
            return capacities

        def free(capacity, terms):
            # Grow a nonoverlapping expansion, low to high. Rounding the
            # occupied sum first can hide both overfill and small vacancies.
            # Only roundoff terms are stopped. The leading word carries
            # the full linear derivative of capacity - pools @ y.
            words = [capacity]
            for i, scale in terms:
                value = jax.lax.optimization_barrier(-scale * y[i])
                for j, word in enumerate(words):
                    value, error = two_sum(value, word)
                    words[j] = jax.lax.stop_gradient(error)
                words.append(value)
            return sum(words[1:], words[0])

        return jnp.stack([free(cap, terms) for cap, terms in zip(capacities, self._site_terms)])

    def _coefficients(self, t, q, dtype):
        f, b = self.coefficients(t, q)
        k = jnp.stack((jnp.asarray(f, dtype), jnp.asarray(b, dtype)))
        if k.shape != (2, self.matrix.shape[1]):
            raise ValueError("expected two coefficient vectors in reaction order")
        return k

    def __call__(self, t, y, q):
        k = self._coefficients(t, q, y.dtype)
        a = jnp.concatenate((y, self._sites(y), jnp.ones(1, y.dtype)))
        rates = k * jnp.prod(a[self._factors], axis=2)
        return rates[0], rates[1]

    def feasible(self, t, y, q):
        k = self._coefficients(t, q, y.dtype)
        sites = self._sites(y)
        valid = _finite_nonnegative(k) & _finite_nonnegative(y) & _finite_nonnegative(sites)
        if self._site_terms and y.dtype in (jnp.float32, jnp.float64):
            # A device can flush a stored positive subnormal before the
            # subtraction. Reject if the missing occupancy could consume
            # the remaining capacity. Unoccupied species do not contribute.
            tiny = jnp.finfo(y.dtype).tiny
            integer = jnp.int32 if y.dtype == jnp.float32 else jnp.int64
            bits = jax.lax.bitcast_convert_type(y, integer)
            subnormal = (bits > 0) & (y < tiny)
            affected = jnp.any(jnp.asarray(self.pools > 0) & subnormal, axis=1)
            limit = jnp.asarray(self.pools.sum(axis=1) * tiny, y.dtype)
            valid &= ~jnp.any(affected & (sites <= limit))
        return valid

    def _pool_tree(self, moving, linear, species):
        """Propagate affine functions of a single free-site activity along a tree."""
        n = len(self.matrix)
        active = np.flatnonzero(moving[n:])
        if len(active) != 1:
            return None
        pool = active[0]
        vacancy = n + pool
        known = {vacancy}
        edges = []
        remaining = list(linear)
        while remaining:
            for j in remaining:
                # Each direction must depend on exactly one unresolved activity.
                ends = np.nonzero(self._orders[:, :, j] * moving)
                if ends[0].tolist() != [0, 1]:
                    return None
                left, right = ends[1]
                if (left in known) != (right in known):
                    forward = left in known
                    parent, child = (left, right) if forward else (right, left)
                    edges.append((j, parent, child, forward))
                    known.add(child)
                    remaining.remove(j)
                    break
            else:
                return None

        def propagate(y, k, target):
            sites = self._sites(y)
            activities = jnp.concatenate((y, sites, jnp.ones(1, y.dtype)))
            fixed = jnp.where(np.r_[moving, False], 1, activities)
            coeff = k * jnp.prod(fixed[self._factors], axis=2)
            # y_i = slope_i * vacancy + intercept_i
            terms = {vacancy: (1.0, 0.0)}
            for j, parent, child, forward in edges:
                a, b = coeff[:, j] if forward else coeff[::-1, j]
                rate = target[j] if forward else -target[j]
                slope, intercept = terms[parent]
                terms[child] = a * slope / b, (a * intercept - rate) / b
            slopes, offsets = jnp.array([terms[i] for i in species]).T
            weights = jnp.asarray(self.pools[pool, species], y.dtype)
            free_site = (sites[pool] - weights @ offsets) / (1 + weights @ slopes)
            return slopes * free_site + offsets

        return propagate

    def _compile(self, basis, nx, pssh, eq, transport):
        """Return the remaining route dimension and a lift, or retain the full DAE."""
        # Transport can enter a steady balance nonlinearly. Even an exact
        # root of the affine proposal at zero may change the physical branch.
        # Pure equilibrium constraints contain no transport terms.
        if transport is not None and len(pssh):
            return None
        nz = len(basis) - nx
        # A QE exchange can move non-PSSH species. Conservatively count every
        # possible algebraic participant, including the implied vacant sites.
        moving = np.any(basis[:, nx:] != 0, axis=1)
        moving = np.r_[moving, (self.pools @ moving) > 0]
        if np.all(self._orders[:, moving].sum(axis=1) <= 1):

            def affine(t, x, q, flux, constraint):
                zero = jnp.zeros(nz, x.dtype)
                z = jnp.linalg.solve(jax.jacfwd(constraint)(zero), -constraint(zero))
                return z, flux

            return _Elimination(0, affine, lambda t, state, p: state[:0])

        # Nonlinear route elimination assumes homogeneous steady balances.
        # In particular a nonzero feed on a removed row needs a particular flux.
        if len(eq) or transport is not None:
            return None
        block = self.matrix[pssh]
        _, singular, vt = np.linalg.svd(block, full_matrices=True)
        if (
            len(singular) < nz
            or singular[-1] <= np.finfo(float).eps * max(block.shape) * singular[0]
        ):
            return None
        routes = vt[nz:].T
        nr = routes.shape[1]
        if not 0 < nr < nz:
            return None

        # An isolated pair of complementary sites can be inverted directly
        # when a reversible step consumes two of one and releases two of the other.
        pairs = []
        for pool, weights in enumerate(self.pools):
            members = np.flatnonzero(weights)
            if len(members) != 1 or weights[members[0]] != 1:
                continue
            i = members[0]
            if i not in pssh:
                continue
            for j, column in enumerate(self._change.T):
                if abs(column[i]) == 2 and np.count_nonzero(column) == 2:
                    pairs.append((int(np.flatnonzero(pssh == i)[0]), pool, j, column[i] > 0))
                    moving[i] = moving[len(basis) + pool] = False
                    break

        free = np.setdiff1d(np.arange(nz), [p[0] for p in pairs])
        quadratic = np.any(self._orders[:, moving].sum(axis=1) > 1, axis=0)
        close = np.flatnonzero(quadratic)
        linear = np.setdiff1d(np.flatnonzero(~quadratic), [p[2] for p in pairs])
        if len(close) != nr or len(linear) != len(free):
            return None

        propagate = self._pool_tree(moving, linear, pssh[free])
        identity = np.array_equal(basis, np.eye(len(basis)))
        contiguous = len(free) and free[-1] - free[0] + 1 == len(free)

        def species(x, z):
            state = jnp.concatenate((x, z))
            return state if identity else jnp.asarray(basis, x.dtype) @ state

        def assemble(fixed, v):
            if contiguous:
                return jnp.concatenate((fixed[:free[0]], v, fixed[free[-1] + 1:]))
            return fixed.at[free].set(v)

        def lift(t, x, q, flux, constraint):
            del constraint
            target = jnp.asarray(routes, x.dtype) @ flux
            k = self._coefficients(t, q, x.dtype)
            fixed = jnp.zeros(nz, x.dtype)
            for pos, pool, j, forward in pairs:
                # Solve a*(cap-h)^2 - b*h^2 = rate on the physical branch.
                a, b = k[:, j] if forward else k[::-1, j]
                rate = target[j] if forward else -target[j]
                cap = jnp.asarray(self.capacities[pool], x.dtype)
                root = jnp.sqrt(a * b * cap**2 + (a - b) * rate)
                fixed = fixed.at[pos].set((a * cap**2 - rate) / (a * cap + root))

            def mismatch(v):
                y = species(x, assemble(fixed, v))
                f, b = self(t, y, q)
                return f - b - target

            if propagate is None:
                zero = jnp.zeros(len(free), x.dtype)
                affine_rows = lambda v: mismatch(v)[linear]
                v = jnp.linalg.solve(jax.jacfwd(affine_rows)(zero), -affine_rows(zero))
            else:
                v = propagate(species(x, fixed), k, target)
            z = assemble(fixed, v)
            if propagate is not None and type(self) is RouteMassAction:
                # Only closure rows remain. Reuse the coefficients at this
                # time and keep the full kinetic residual for acceptance.
                y = species(x, z)
                activities = jnp.concatenate((y, self._sites(y), jnp.ones(1, x.dtype)))
                rates = k[:, close] * jnp.prod(activities[self._factors[:, close]], axis=2)
                return z, rates[0] - rates[1] - target[close]
            return z, mismatch(v)[close]

        def start(t, state, q):
            y = jnp.asarray(basis, state.dtype) @ state
            f, b = self(t, y, q)
            return jnp.asarray(routes.T, state.dtype) @ (f - b)

        return _Elimination(nr, lift, start)
