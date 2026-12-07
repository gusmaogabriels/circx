"""Prescribed-gas backward-Euler nodes for declared lump and vanish limits."""

from numbers import Integral
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from circx.core.solvers.feasible_root import feasible_root


def scaled_declaration(mech, chemistry):
    gas = tuple(mech.gas)
    ads = tuple(mech.adsorbates)
    scaled = tuple(mech.quasi_steady)
    if not gas or not ads or not mech.steps or len(set(gas)) != len(gas) or len(set(ads)) != len(ads):
        raise ValueError('scaled reductions require distinct ordered species and reaction steps')
    if len({q['index'] for q in scaled}) != len(scaled):
        raise ValueError('repeated scaled species')
    vanished = {q['index']: i for i, q in enumerate(scaled)}
    if any(i is not None and i not in range(len(ads)) for i in vanished):
        raise ValueError('scaled species outside the parsed adsorbate list')
    negative_power = any(s['rate_sites'] < 0 for s in mech.steps)
    if chemistry == 'lump' and (scaled or not negative_power):
        raise ValueError('lump requires an inverse vacancy power and no vanished species')
    if chemistry == 'vanish' and not scaled:
        raise ValueError('vanish requires an explicit quasi-steady declaration')
    if mech.equilibrated_steps or any(s['denominator'] is not None for s in mech.steps):
        raise NotImplementedError('mixed equilibrium or rational denominator with scaled rows')
    # stoichiometric changes and kinetic powers are separate for a lumped step.
    g = np.zeros((len(gas), len(mech.steps)))
    s = np.zeros((len(ads), len(mech.steps)))
    for j, step in enumerate(mech.steps):
        for left, sign in ((True, -1), (False, 1)):
            species = step['gas_reactant' if left else 'gas_product']
            if species is not None:
                g[gas.index(species), j] += sign
            for i, count in step['reactants' if left else 'products'].items():
                if i not in range(len(ads)) or not isinstance(count, Integral) or count <= 0:
                    raise ValueError('invalid adsorbate stoichiometry')
                s[i, j] += sign * count
            direction = 'forward' if left else 'reverse'
            if (left or step['reversible']) and not step[direction + '_unit']:
                index = step[direction + '_index']
                if not isinstance(index, Integral) or index not in range(mech.n_slots):
                    raise ValueError('invalid packed kinetic slot')
        if not all(isinstance(step[key], Integral) for key in ('rate_sites', 'sites_right')):
            raise ValueError('scaled rows require integer vacancy powers')
    return g, s, vanished


def build_scaled_node(mech, declaration, activity, domain, atol, iterations):
    gas_stoich, surf_stoich, vanished = declaration
    gas_stoich, surf_stoich = jnp.asarray(gas_stoich), jnp.asarray(surf_stoich)
    states = np.array([i for i in range(len(mech.adsorbates)) if i not in vanished], dtype=int)
    if len(states) == 0 and None in vanished:
        raise ValueError('a vanished vacancy requires a remaining occupied state')
    saturated = None in vanished
    m = len(states) - int(saturated)
    n_logs = len(vanished) + int(None not in vanished)
    gas_index = {name: i for i, name in enumerate(mech.gas)}
    vacancy_log = vanished.get(None, n_logs - 1)

    def retained(x):
        if saturated:
            return jnp.concatenate([(1 - jnp.sum(x[:m]))[None], x[:m]])
        return x[:m]

    def rates(x, y, k):
        scale = jnp.exp(x[m:])
        effective = jnp.zeros(len(mech.adsorbates), dtype=x.dtype).at[states].set(retained(x))
        for i, index in vanished.items():
            if i is not None:
                effective = effective.at[i].set(scale[index])
        vacancy = scale[vacancy_log]

        def term(step, direction, ads_side, gas_side, exponent):
            prod = 1.0 if step[direction + '_unit'] else k[step[direction + '_index']]
            for i, power in step[ads_side].items():
                prod = prod * effective[i]**power
            if step[gas_side] is not None:
                prod = prod * y[gas_index[step[gas_side]]]
            return prod * vacancy**step[exponent]

        net = []
        for step in mech.steps:
            rate = term(step, 'forward', 'reactants', 'gas_reactant', 'rate_sites')
            if step['reversible']:
                rate -= term(step, 'reverse', 'products', 'gas_product', 'sites_right')
            net.append(rate)
        return jnp.stack(net)

    def advance(C, theta, k, dt, beta, divisor):
        y = activity(C)
        initial = theta[states]
        def equation(x):
            increments = surf_stoich @ (rates(x, y, k) * dt / divisor)
            balances = retained(x) - initial - increments[states]
            extra = [increments[i] for i in vanished if i is not None]
            if not saturated:
                extra.append(jnp.exp(x[m + vacancy_log]) + x[:m].sum() - 1)
            return jnp.concatenate([balances, jnp.asarray(extra, dtype=C.dtype)])

        def feasible(x):
            return (jnp.all(jnp.isfinite(x)) & jnp.all(retained(x) >= 0)
                    & jnp.all(jnp.isfinite(jnp.exp(x[m:]))) & jnp.all(jnp.exp(x[m:]) > 0))

        logs = jnp.zeros(n_logs, dtype=C.dtype)
        if not saturated:
            logs = logs.at[vacancy_log].set(jnp.log(jnp.maximum(1-initial.sum(), 1e-15)))
        coords = initial[1:] if saturated else initial
        if vanished:
            # At the initial physical coverages, estimate the fast balances in
            # positive linear coordinates. This changes only the Newton seed.
            def fast(w):
                trial = jnp.concatenate([coords, logs.at[:len(w)].set(jnp.log(w))])
                change = (dt/divisor) * (surf_stoich @ rates(trial, y, k))
                return jnp.stack([1-initial.sum()-change[states].sum() if i is None
                                  else change[i] for i in vanished])

            def improve(_, w):
                step = jnp.linalg.solve(jax.jacfwd(fast)(w), fast(w))
                proposal = jnp.clip(w - step, w * 0.1, w * 100.0)
                return jnp.where(jnp.all(jnp.isfinite(proposal)), proposal, w)

            w = jax.lax.fori_loop(0, 12, improve, jnp.ones(len(vanished), dtype=C.dtype))
            logs = logs.at[:len(w)].set(jnp.log(w))
        guess = jax.lax.stop_gradient(jnp.concatenate([coords, logs]))
        root = feasible_root(equation, guess, jnp.full_like(guess, atol), feasible,
                             iterations=iterations, early_stop=True)
        raw = equation(root)
        cover = jnp.zeros_like(theta).at[states].set(retained(root))
        extent = dt * rates(root, y, k) / divisor
        gas_change = beta * (gas_stoich @ extent)
        valid = (domain(C, cover, k) & feasible(root) & jnp.all(jnp.isfinite(raw))
                 & (jnp.max(jnp.abs(raw)) <= atol))
        factor = jax.lax.stop_gradient(jnp.where(valid, 1., jnp.nan))
        empty = jnp.zeros((0,), dtype=C.dtype)
        return dict(surface=cover*factor, kinetic_extent=extent*factor, equilibrium_extent=empty,
                    gas_if_inventory_updated=(C+gas_change)*factor, gas_increment=gas_change*factor,
                    constraint_at_inventory_update=empty, certificate=dict(raw_residual=raw, valid=valid))
    return SimpleNamespace(step=advance)
