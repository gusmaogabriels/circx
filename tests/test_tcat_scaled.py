"""Analytic backward-Euler controls for the declared scaled-coordinate routes."""
from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.mkm.reactors.tcat_declared import compile_axial_integrator
from tests import _tcat_declared_fixture as fixture

jax.config.update("jax_enable_x64", True)


def compile_example(mode, vanished=()):
    mech, bed, grid, operators = fixture.configuration()
    adsorption, reaction = deepcopy(mech.steps)
    mech.equilibrated_steps = ()
    mech.quasi_steady = tuple({"index": idx} for idx in vanished)
    mech.n_slots = 1
    if mode == "lump":
        # X* -> B with inverse vacancy dependence in the rate law.
        reaction["rate_sites"] = -1
        mech.steps = (reaction,)
    else:
        # A + * -> X*, X* -> B. The reference term for the vanished
        # coordinate has coefficient one in the chosen scaled coordinates.
        adsorption.update(constraint=None, reversible=False, equilibrium_index=None,
                          forward_index=0, forward_unit=False)
        reaction.update(forward_unit=True, forward_index=None)
        mech.steps = (adsorption, reaction)
    return compile_axial_integrator(mech, bed, grid, operators, velocity="frozen",
                                    rate_basis="per-site", chemistry=mode)


def test_lump_implicit_step_and_derivative():
    integrate, outlet = compile_example("lump")
    initial = 0.35
    c = jnp.array([0.2, 0.03])
    theta = jnp.array([initial])
    dt = 0.1

    def step(k):
        return integrate.node.step(c, theta, jnp.array([k]), dt, 1.0, 1.0)

    def analytic(k):
        a = 1 + initial + dt * k
        return 2 * initial / (a + jnp.sqrt(a*a - 4*initial))

    k = 0.6
    result = step(k)
    assert result["certificate"]["valid"]
    np.testing.assert_allclose(result["surface"], [analytic(k)], atol=1e-12)
    np.testing.assert_allclose(result["gas_increment"], [0, initial-analytic(k)], atol=1e-12)
    np.testing.assert_allclose(jax.grad(lambda value: step(value)["surface"][0])(k),
                               jax.grad(analytic)(k), rtol=1e-8)
    invalid = jnp.ones((fixture.NODES, 1))
    obs, cert = outlet.with_certificate(jnp.array([k]), jnp.array(fixture.INLET),
                                        invalid, jnp.array(fixture.INITIAL_GAS))
    assert np.isposinf(cert) and np.isnan(obs).all()


@pytest.mark.parametrize(("vanished", "coverage", "turnover"), [
    ((0,), 0.0, 0.6*0.2),
    ((None,), 1.0, 1.0),
])
def test_vanishing_inventory_preserves_finite_throughput(vanished, coverage, turnover):
    integrate, _ = compile_example("vanish", vanished)
    c, theta, k = jnp.array([0.2, 0.03]), jnp.array([coverage]), jnp.array([0.6])
    result = integrate.node.step(c, theta, k, 0.1, 1.0, 1.0)
    assert result["certificate"]["valid"]
    np.testing.assert_array_equal(result["surface"], theta)
    np.testing.assert_allclose(result["kinetic_extent"], [0.1*turnover]*2, atol=1e-10)
    np.testing.assert_allclose(result["gas_increment"], [-0.1*turnover, 0.1*turnover], atol=1e-10)
