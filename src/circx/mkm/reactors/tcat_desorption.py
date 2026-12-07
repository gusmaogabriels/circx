"""Compose a prescribed-gas node with exact desorption-equilibrium coordinates."""

import jax
import jax.numpy as jnp

from circx.core.solvers.declared_node import DeclaredNode, build_declared_node
from circx.core.solvers.feasible_root import feasible_root


def desorption_seed(mechanism, total_concentration):
    """Support a single elementary A* <-> A(g) + vacancy in mole-fraction units."""
    if (
        len(mechanism.equilibrated_steps) != 1
        or mechanism.activity_basis != "mole_fraction"
    ):
        raise ValueError("expected one declared equilibrium in mole-fraction units")
    step = mechanism.steps[mechanism.equilibrated_steps[0]]
    if (
        not step["reversible"]
        or len(step["reactants"]) != 1
        or step["products"]
        or step["gas_reactant"]
        or not step["gas_product"]
        or step["sites_left"] != 0
        or step["sites_right"] != 1
        or next(iter(step["reactants"].values())) != 1
    ):
        raise ValueError("expected an elementary A* <-> A(g) + vacancy")
    ads_index = next(iter(step["reactants"]))
    gas_index = mechanism.gas.index(step["gas_product"])
    keep = jnp.asarray(
        [i for i in range(len(mechanism.adsorbates)) if i != ads_index], dtype=jnp.int32
    )
    slot = step["equilibrium_index"]

    def factory(**kwargs):
        if kwargs["gas_mode"] != "prescribed":
            raise ValueError(
                "this elimination requires prescribed gas at the reaction stage"
            )
        full = build_declared_node(**kwargs)
        # The reduced solve already determines every coordinate. Further Newton
        # updates can erode the relative accuracy of a trace adsorbate even when
        # the full residual is at roundoff. Check and differentiate all original
        # equations at the reconstructed root using the existing IFT contract.
        certify = build_declared_node(**dict(kwargs, iterations=0))
        stoich = jnp.asarray(kwargs["surface_kinetic"])
        bounds = jnp.asarray(kwargs["residual_bounds"])[len(mechanism.gas) :][keep]
        rates = kwargs["kinetic_rates"]

        def advance(gas, initial, k, dt, beta, divisor, *, seed=None):
            if seed is not None:
                return full.step(gas, initial, k, dt, beta, divisor, seed=seed)
            fraction = gas[gas_index] / total_concentration
            share = fraction / (k[slot] + fraction)

            def lift(other):
                bound = share * (1 - jnp.sum(other))
                return (
                    jnp.zeros_like(initial).at[keep].set(other).at[ads_index].set(bound)
                )

            def surface_row(other):
                cover = lift(other)
                return cover - initial - stoich @ (dt * rates(gas, cover, k) / divisor)

            other = initial[keep]
            if keep.size:
                other = feasible_root(
                    lambda x: surface_row(x)[keep],
                    initial[keep],
                    bounds,
                    lambda x: kwargs["admissible"](gas, lift(x), k),
                    iterations=kwargs["iterations"],
                    early_stop=False,
                )
            # S_e[ads_index] = -1, so the signed desorption extent is -row.
            xi = -surface_row(other)[ads_index]
            seed = jax.lax.stop_gradient(jnp.concatenate((gas, lift(other), xi[None])))
            return certify.step(gas, initial, k, dt, beta, divisor, seed=seed)

        return DeclaredNode(step=advance, residual=full.residual)

    factory.route_name = "desorption-equilibrium-elimination-seed"
    return factory
