"""Regression for gas-source reconstruction under surface stationarity."""
import jax
import jax.numpy as jnp
import numpy as np

from circx.mkm.pssh import pssh
from circx.mkm.reactors.solver_contract import gas_conservation_rows, make_steady_gas_source


def test_steady_gas_source_resolves_two_independent_fluxes():
    # Two site pools and two independent gas conversions. Large opposing
    # adsorption/desorption contributions contaminate only the reactant rows.
    # Joint desorption couples the site pools and conserves both gas totals.
    forward = np.array([
        [-1, 0, 0, 0, 0], [0, 1, 0, 0, 1],
        [0, 0, -1, 0, 0], [0, 0, 0, 1, 1],
        [-1, 1, 0, 0, 1], [1, -1, 0, 0, -1],
        [0, 0, -1, 1, 1], [0, 0, 1, -1, -1],
    ], dtype=float)
    matrix = np.stack((forward, -forward), axis=2).reshape(8, 10)
    model = pssh(jnp.asarray(matrix), ['A_g', 'B_g', 'C_g', 'D_g',
                                       '*_s', 'A*_s', '*_h', 'C*_h'])
    source = jax.jit(make_steady_gas_source(model))
    rates = jnp.array([1e14 + 3., 1e14, 3., .5,
                       1e12 + 3.75, 1e12, 4., .25, .5, .25])
    expected = np.array([-2.75, 2.75, -4., 4.])
    raw = matrix[:4] @ rates
    assert np.max(np.abs(raw - expected)) == .25
    np.testing.assert_allclose(source(rates), expected, rtol=0., atol=1e-12)
    np.testing.assert_array_equal(source(jnp.zeros_like(rates)), np.zeros(4))
    derivative = jax.jacfwd(source)(rates)
    invariants = np.asarray(gas_conservation_rows(model))
    assert invariants.shape == (2, 4)
    np.testing.assert_allclose(invariants @ derivative, 0., atol=1e-13)
