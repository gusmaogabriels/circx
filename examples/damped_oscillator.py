"""A mechanical ODE using CIRCX's existing general callback integrator.

The state is [displacement, velocity]. Both entries may be negative. No
species, reaction matrix, site fractions or chemical constraints are required.
"""
import jax.numpy as jnp

from circx.core.integration.finite_rate import finite_rate_integrate


def dynamics(t, state, parameters):
    """x'' + 2 gamma x' + omega**2 x = 0, in consistent length/time units."""
    del t
    position, velocity = state
    omega, gamma = parameters['omega'], parameters['gamma']
    return jnp.stack((velocity, -omega**2 * position - 2 * gamma * velocity))


def admissible(t, state, parameters):
    del t
    return (jnp.all(jnp.isfinite(state))
            & jnp.isfinite(parameters['omega'])
            & jnp.isfinite(parameters['gamma'])
            & (parameters['omega'] > 0)
            & (parameters['gamma'] >= 0))


def simulate(times, initial, parameters, **options):
    """Return all requested states and diagnostics using backward Euler."""
    return finite_rate_integrate(dynamics, admissible, times, initial,
                                 parameters, **options)
