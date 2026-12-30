"""Small registered examples sharing the general ODE interface."""
import jax
import jax.numpy as jnp
from ._api import BackwardEuler, ODEProblem, _finite_nonnegative
from .specs import parse_spec


def oscillator_rhs(t, state, p):
    del t
    x, v = state
    return jnp.stack((v, -p["omega"]**2*x - 2*p["gamma"]*v))


def oscillator_domain(t, state, p):
    del t
    return jnp.all(jnp.isfinite(state)) & (p["omega"] > 0) & (p["gamma"] >= 0)


def gas_rhs(t, state, p):
    del t
    matrix = jnp.asarray([[-1., 1.], [1., -1.]], dtype=state.dtype)
    return matrix @ (p["k"]*state)


def cstr_rhs(t, state, p):
    return gas_rhs(t, state, p) + p["dilution"]*(p["inlet"]-state)


def gas_domain(t, state, p):
    del t
    return _finite_nonnegative(state) & _finite_nonnegative(p["k"])


def cstr_domain(t, state, p):
    return gas_domain(t, state, p) & _finite_nonnegative(p["dilution"]) & _finite_nonnegative(p["inlet"])


def prepare_spec(value):
    """Validate and construct arrays outside JIT without changing global precision.

    Returns problem, live parameters, grid and method. Enable JAX x64 before
    preparing a float64 request.
    """
    spec = parse_spec(value)
    if spec.precision == "float64" and not jax.config.jax_enable_x64:
        raise ValueError("float64 requested but JAX x64 is disabled. Enable it before preparing arrays.")
    dtype = jnp.float64 if spec.precision == "float64" else jnp.float32
    functions = {"damped_oscillator": (oscillator_rhs, oscillator_domain),
                 "gas_batch": (gas_rhs, gas_domain), "gas_cstr": (cstr_rhs, cstr_domain)}
    rhs, domain = functions[spec.model]
    parameters = {k: jnp.asarray(v, dtype=dtype) for k, v in spec.parameters.model_dump().items()}
    problem = ODEProblem(rhs, jnp.asarray(spec.initial, dtype=dtype), domain)
    return problem, parameters, jnp.asarray(spec.grid, dtype=dtype), BackwardEuler(**spec.solver.model_dump())
