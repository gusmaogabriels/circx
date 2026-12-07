"""Exercise the one-adsorbate limiting case, where no slow coordinates remain."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from circx.mkm.reactors.tcat_declared import compile_axial_integrator
from circx.mkm.reactors.tcat_desorption import desorption_seed
from tests import _tcat_declared_fixture as fixture


@pytest.mark.parametrize("constant", [2.0, 2e18])
def test_desorption_only_state_has_analytic_coverage_and_sensitivity(constant):
    jax.config.update("jax_enable_x64", True)
    m, bed, grid, ops = fixture.configuration(activity_basis="mole_fraction")
    m.steps[0].update(
        reactants={0: 1},
        products={},
        gas_reactant=None,
        gas_product="A",
        sites_left=0,
        sites_right=1,
        rate_sites=0,
    )
    integrate, _ = compile_axial_integrator(
        m, bed, grid, ops, node_factory=desorption_seed(m, fixture.TOTAL)
    )
    k = jnp.array([0.14, constant])
    inlet, theta, c = map(jnp.asarray, (fixture.INLET, fixture.OCCUPIED, fixture.INITIAL_GAS))

    def first(log_k):
        _, s, _ = integrate(k.at[1].set(jnp.exp(log_k)), inlet, theta, c)
        return s[1, 0, 0]

    actual, slope = jax.jvp(first, (jnp.log(k[1]),), (jnp.array(1.0),))
    y = float(0.5 * (inlet[0, 0] + inlet[1, 0]) / fixture.TOTAL)
    exact = y / (y + constant)
    np.testing.assert_allclose(actual, exact, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(slope, -exact * (1 - exact), rtol=1e-13, atol=0.0)
