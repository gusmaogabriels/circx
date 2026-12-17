"""Seed a single surface dissociation using its mass-action product."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from circx.core.solvers.declared_node import DeclaredNode, build_declared_node


class Pivot(NamedTuple):
    parent: int
    fragments: tuple
    slot: int
    forward: bool


def dissociation(steps, equilibrium):
    """Recognize X + vacancy ⇌ Y + Z in either direction, including Y = Z."""
    if len(equilibrium) != 1:
        return None
    row = steps[equilibrium[0]]
    if row['gas_reactant'] is not None or row['gas_product'] is not None:
        return None
    # A kinetic step with gas on both sides could couple the gas equations.
    if any(s['gas_reactant'] is not None and s['gas_product'] is not None for s in steps):
        return None
    sites = row['sites_left'], row['sites_right']
    if sites not in ((1, 0), (0, 1)):
        return None
    forward = sites == (1, 0)
    single, pair = row['reactants'], row['products']
    if not forward:
        single, pair = pair, single
    if len(single) != 1 or sum(pair.values()) != 2:
        return None
    (parent, power), = single.items()
    if parent in pair or power != 1:
        return None
    return Pivot(parent, tuple(pair.items()), row['equilibrium_index'], forward)


def _free_sites(theta):
    if theta.shape[0] == 1:
        return 1.0 - jnp.sum(theta)
    # Knuth TwoSum on signed terms. The compensation preserves small
    # vacancies when the sum of coverages is close to one.
    accum = jnp.ones((), theta.dtype)
    low = jnp.zeros((), theta.dtype)
    for x in theta:
        tmp = accum - x
        part = tmp - accum
        low = low + ((accum - (tmp - part)) + (-x - part))
        accum = tmp
    return accum + low


def _within_sites(theta):
    # The single-coverage inequality is exact and needs no compensated sum.
    if theta.size == 1:
        return jnp.sum(theta) <= 1
    return _free_sites(theta) >= 0


def _column_trial(x, err, jac, bounds, residual=None):
    """Minimize the weighted linear defect along its strongest column."""
    weighted = jac / bounds[:, None]
    col = jnp.argmax(jnp.max(jnp.abs(weighted), axis=0))
    if residual is None:
        v = weighted[:, col]
    else:
        direction = jnp.zeros_like(x).at[col].set(1.)
        v = jax.jvp(residual, (x,), (direction,))[1] / bounds
    scale = jnp.maximum(1., jnp.max(jnp.abs(v)))
    v = v / scale
    denom = v @ v
    dx = -(v @ (err / bounds)) / jnp.where(denom > 0., denom, 1.) / scale
    return x.at[col].add(dx)


def _coverage_seed(residual, guess, bounds, parent, iterations):
    """Backtrack only the dimensionless coverage proposal before certification.

    A roundoff-sized negative component from a dense solve at a zero coverage
    remains negative under every positive damping. Snap only such trial values
    to the boundary, recompute the residual and require strict improvement.
    The pivot denominator must remain positive. The full physical root below
    still owns feasibility, residual bounds and implicit derivatives.
    """
    eps = jnp.finfo(guess.dtype).eps
    target = jnp.minimum(bounds, 2e-14)

    def norm(value):
        return jnp.max(jnp.abs(value / bounds))

    def feasible(y):
        # Without a QE pivot the unknowns are all physical coverages.
        domain = _within_sites(y) if parent is None else y[parent] > 0
        return domain & jnp.all(y >= 0)

    def needed(state):
        count, _, value = state
        return (count < iterations) & jnp.any(jnp.abs(value) > target)

    def correct(state):
        count, x, value = state
        jac = jax.jacfwd(residual)(x)
        trial = x + jnp.linalg.solve(jac, -value)
        trial = jnp.where((trial < 0) & (trial >= -64 * eps), 0., trial)
        if parent is None:
            # Remove a stiff component of the nonlinear trial error using
            # a fresh directional derivative at the trial point.
            err = residual(trial)
            alternative = _column_trial(trial, err, jac, bounds, residual)
            take = feasible(alternative) & (norm(residual(alternative)) < norm(err))
            trial = jnp.where(take & (norm(err) > 0.01), alternative, trial)
        direction = trial - x

        def improves(y, error):
            return feasible(y) & (norm(error) < norm(value))

        def retry(step):
            halves, y, error = step
            return (halves < 24) & ~improves(y, error)

        def halve(step):
            halves = step[0] + 1
            y = x + (.5 ** halves) * direction
            return halves, y, residual(y)

        _, y, error = jax.lax.while_loop(retry, halve, (0, trial, residual(trial)))
        moved = improves(y, error)
        return (jnp.where(moved, count + 1, iterations),
                jnp.where(moved, y, x), jnp.where(moved, error, value))

    _, result, defect = jax.lax.while_loop(needed, correct, (0, guess, residual(guess)))
    if parent is None:
        # A Newton direction can round back to the current state. Try the
        # strongest residual column separately, then re-evaluate all rows.
        def refine(state):
            j, x, err = state
            trial = _column_trial(x, err, jax.jacfwd(residual)(x), bounds)
            value = residual(trial)
            better = feasible(trial) & (norm(value) < norm(err))
            return (jnp.where(better, j + 1, 3),
                    jnp.where(better, trial, x), jnp.where(better, value, err))

        _, result, defect = jax.lax.while_loop(
            lambda s: (s[0] < 3) & (norm(s[2]) > 0.05),
            refine, (0, result, defect))
    valid = feasible(result) & jnp.all(jnp.abs(defect) <= bounds)
    return jnp.where(valid, result, jnp.full_like(result, jnp.nan))


def build_dissociation_node(pivot, exchange, **options):
    """Use a reduced Newton proposal and the original full residual for AD."""
    parent, fragments, slot, forward = pivot
    finite = options['gas_mode'] == 'finite'
    full = build_declared_node(**options)
    certify = build_declared_node(**dict(options, iterations=0))
    sk = jnp.asarray(options['surface_kinetic'])
    se = jnp.asarray(options['surface_equilibrium'])[:, 0]
    ng = len(options['gas_kinetic'])
    atol = jnp.asarray(options['residual_bounds'][ng:-1])

    def advance(gas, initial, k, dt, beta, divisor, *, seed=None):
        if seed is not None or options['iterations'] == 0:
            return full.step(gas, initial, k, dt, beta, divisor, seed=seed)
        h = dt / divisor
        # Hold the larger factor as the independent variable for this solve.
        # This includes a completely occupied precursor or an empty surface.
        vacancy0 = 1 - initial.sum()
        keep_parent = initial[parent] > vacancy0

        def reconstruct(u):
            product = jnp.asarray(1., u.dtype)
            for index, power in fragments:
                product = product * u[index]**power
            pair = product / k[slot] if forward else product * k[slot]
            other = pair / u[parent]
            vacancy = jnp.where(keep_parent, other, u[parent])
            theta = u.at[parent].set(jnp.where(keep_parent, u[parent], other))
            end = gas
            if finite:
                source, loss = exchange(theta, k)
                end = (gas + beta*h*source) / (1 + beta*h*loss)
            extent = h * options['kinetic_rates'](end, theta, k)
            row = theta - initial - sk @ extent
            # The precursor coefficient is exactly -1 or +1.
            xi = row[parent] / se[parent]
            residual = (row - se*xi).at[parent].set(vacancy + theta.sum() - 1)
            return residual, end, theta, xi

        factor = jnp.maximum(initial[parent], vacancy0)
        guess = initial.at[parent].set(jnp.where(factor > 0, factor, 0.5))
        u = _coverage_seed(lambda x: reconstruct(x)[0], guess, atol, parent,
                           options['iterations'])
        _, end, theta, xi = reconstruct(u)
        # Pivoting only changes the seed. The complete physical root owns
        # acceptance, signed extents and all implicit derivatives.
        start = jax.lax.stop_gradient(jnp.concatenate((end, theta, xi[None])))
        return certify.step(gas, initial, k, dt, beta, divisor, seed=start)

    return DeclaredNode(step=advance, residual=full.residual)
