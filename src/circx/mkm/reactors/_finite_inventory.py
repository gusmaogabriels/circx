"""Fully kinetic mass-action proposal for a finite or prescribed gas node."""

import jax
import jax.numpy as jnp

from circx.core.solvers.declared_node import DeclaredNode, build_declared_node
from ._dissociation import _coverage_seed, _free_sites, dissociation


def build_kinetic_node(steps, exchange, *, speed_factors=None, quadratic_retry=False, **options):
    """Eliminate diagonal gas exchange only while finding a starting point."""
    full = build_declared_node(**options)
    certify = build_declared_node(**dict(options, iterations=0))
    sk = jnp.asarray(options['surface_kinetic'])
    ng = len(options['gas_kinetic'])
    bounds = jnp.asarray(options['residual_bounds'][ng:])
    terms = ()
    if quadratic_retry:
        from ._quadratic_seed import retry_seed, surface_pairs
        terms = surface_pairs(steps)
    dimers = []
    for i, step in enumerate(steps):
        pivot = dissociation(steps, (i,))
        if pivot and step['reversible'] and len(pivot.fragments) == 1:
            slots = step['forward_index'], step['reverse_index']
            dimers.append((i, pivot.parent, pivot.fragments[0][0],
                           *(slots if pivot.forward else slots[::-1])))

    def advance(gas, initial, k, dt, beta, divisor, *, seed=None):
        if seed is not None or options['iterations'] == 0:
            return full.step(gas, initial, k, dt, beta, divisor, seed=seed)
        h = dt / divisor

        def evaluate(theta, interval):
            end = gas
            if options['gas_mode'] == 'finite':
                source, loss = exchange(theta, k)
                end = (gas + beta * interval * source) / (1 + beta * interval * loss)
            extent = interval * options['kinetic_rates'](end, theta, k)
            return theta - initial - sk @ extent, end

        # An initially absent fragment has zero recombination derivative.
        # Estimate a trial concentration only. Both directions remain kinetic.
        guess = initial
        if dimers:
            vacancy = _free_sites(initial)
            predicted = initial - evaluate(initial, h)[0]
            for index, parent, fragment, forward, reverse in dimers:
                # A shared multiplier changes speed but cancels in the ratio.
                speed = h * k[reverse]
                if speed_factors is not None:
                    speed = speed * speed_factors(k)[index]
                active = (speed > 1) & (initial[fragment] == 0)
                ratio = k[forward] / jnp.where(active, k[reverse], 1.)
                trial = jnp.sqrt(ratio * jnp.clip(predicted[parent], 0., vacancy) * vacancy)
                guess = guess.at[fragment].set(jnp.where(active, trial, guess[fragment]))
            guess = jnp.where(_free_sites(guess) >= 0, guess, initial)

        def solve(x, interval):
            return _coverage_seed(lambda y: evaluate(y, interval)[0], x,
                                  bounds, None, options['iterations'])

        theta = solve(guess, h)
        # Continue the proposal from smaller intervals on failure. Every
        # trial refers to the SAME initial inventories and the final residual
        # and implicit derivatives always use the original interval.
        failed = ~jnp.all(jnp.isfinite(theta))

        def retry(state):
            j, x = state
            candidate = solve(x, h * 2. ** (j - 10))
            return j + 1, jnp.where(jnp.all(jnp.isfinite(candidate)), candidate, x)

        _, theta = jax.lax.while_loop(lambda state: failed & (state[0] <= 10),
                                      retry, (0, jnp.where(failed, guess, theta)))
        if terms:
            theta = retry_seed(lambda z: evaluate(z, h)[0], initial, theta, failed,
                               k, h, sk, terms, bounds, speed_factors)
        _, end = evaluate(theta, h)
        start = jax.lax.stop_gradient(jnp.concatenate((end, theta)))
        return certify.step(gas, initial, k, dt, beta, divisor, seed=start)

    return DeclaredNode(step=advance, residual=full.residual)
