"""Seed a single surface dissociation using its mass-action product."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from circx.core.solvers.declared_node import DeclaredNode, build_declared_node
from circx.core.solvers.feasible_root import feasible_root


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
        u = feasible_root(lambda x: reconstruct(x)[0], guess, atol,
                          lambda x: (x[parent] > 0) & jnp.all(x >= 0),
                          iterations=options['iterations'])
        _, end, theta, xi = reconstruct(u)
        # Pivoting only changes the seed. The complete physical root owns
        # acceptance, signed extents and all implicit derivatives.
        start = jax.lax.stop_gradient(jnp.concatenate((end, theta, xi[None])))
        return certify.step(gas, initial, k, dt, beta, divisor, seed=start)

    return DeclaredNode(step=advance, residual=full.residual)
