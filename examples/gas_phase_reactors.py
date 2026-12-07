"""Gas-only A <-> B in a constant-volume batch reactor or equal-flow CSTR.

Rates use mol / gas-volume / time. There are no adsorbates, site capacities,
PSSH solves or spatial operators. The existing CIRCX finite-rate integrator
advances both species. It is backward Euler, so root tolerance does not replace
time-grid refinement. No numerical calculation occurs on import.
"""
import jax.numpy as jnp

from circx.core.integration.finite_rate import finite_rate_integrate


def reaction_source(t, concentrations, parameters):
    """Directional homogeneous rates mapped through the stoichiometric matrix."""
    del t
    matrix = jnp.asarray([[-1., 1.], [1., -1.]], dtype=concentrations.dtype)
    rates = parameters['k'] * concentrations
    return matrix @ rates


def cstr_rhs(t, concentrations, parameters):
    """Equal inlet/outlet volumetric flow, dilution = Q / V, constant volume."""
    flow = parameters['dilution'] * (parameters['inlet'] - concentrations)
    return reaction_source(t, concentrations, parameters) + flow


def admissible(t, concentrations, parameters):
    del t
    return (jnp.all(jnp.isfinite(concentrations))
            & jnp.all(concentrations >= 0.)
            & jnp.all(parameters['k'] >= 0.)
            & (parameters['dilution'] >= 0.)
            & jnp.all(parameters['inlet'] >= 0.))


def simulate(kind, times, initial, parameters, **root_options):
    """Return the complete history and root diagnostics, never just an outlet.

    ``kind`` is static ('batch' or 'cstr'). ``parameters`` is a live PyTree with
    k=[k_forward,k_reverse], dilution=Q/V and inlet=[c_A,in,c_B,in]. A batch
    ignores the inlet and dilution in its balance. Pass floating state arrays.
    """
    if kind not in ('batch', 'cstr'):
        raise ValueError("kind must be 'batch' or 'cstr'")
    rhs = reaction_source if kind == 'batch' else cstr_rhs
    return finite_rate_integrate(rhs, admissible, times, initial, parameters,
                                 **root_options)
