"""Fixed-pressure CSTR. Absolute inlet pressure, inlet volumetric flow at reactor T."""
from math import sqrt

import numpy as np
import pytest

from circx.units import UnitMismatch, dimension


def test_pressure_source_dimensions():
    # Base dimensions are amount, length, time, pressure, temperature.
    units = {"density": (1, -3, 0, 0, 0), "rate": (0, 0, -1, 0, 0),
             "p": (0, 0, 0, 1, 0), "tau": (0, 0, 1, 0, 0),
             "R": (-1, 3, 0, 1, -1), "T": (0, 0, 0, 0, 1)}
    assert dimension("density*rate*R*T", units) == dimension("p/tau", units)
    with pytest.raises(UnitMismatch):
        dimension("p/tau + density*rate", units)


@pytest.fixture(scope="module")
def expanding_reactor():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from circx.mkm.pssh import pssh

    # A2 -> 2A increases total molar flow. Two pools of vacant conformers
    # exchange independently. Interleaved species also exercise PSSH ordering.
    # Choose the loading for unit Damköhler number at 1 bar and tau = 1 s.
    # The dimer fraction y satisfies y² + 2y - 1 = 0 and Qout/Qin = 1+y.
    M = jnp.array([[-1., 1., 0, 0, 0, 0], [0, 0, -1., 1., 0, 0],
                   [0, 0, 0, 0, 1., -1.], [2., -2., 0, 0, 0, 0],
                   [0, 0, 0, 0, -1., 1.], [0, 0, 1., -1., 0, 0]])
    labels = ["A2_g", "*_s", "vacB*_h", "A_g", "*_h", "vacB*_s"]
    model = pssh(M, labels, fnormalized=False)
    model.site_capacity = jnp.array([.4, .8])
    params = [jnp.array([0., -70., 0., 0., 0., 0.])]
    rt_bar = 8.31446261815324 * 548 / 100000
    settings = dict(T=548., P=1e5, tau=1., W_cat=1., V=1e-3,
                    rhoa=6.022e23 * 1e-3 / rt_bar, lr=0.3, n_iter_gas=60)
    return model, params, rt_bar, settings


def test_isothermal_expanding_gas_in_bar_and_moles_per_cubic_metre(expanding_reactor):
    import jax.numpy as jnp
    from circx.mkm.reactors.cstr_solver import cstr_steady_state

    model, params, rt_bar, settings = expanding_reactor
    expected = np.array([sqrt(2) - 1, 2 - sqrt(2)])
    for basis, unit_scale in (("partial_pressure_bar", 1.), ("concentration_mol_m3", 1 / rt_bar)):
        feed = jnp.array([unit_scale, 0.])
        sol = cstr_steady_state(model, params, feed, **settings, gas_basis=basis)
        np.testing.assert_allclose(np.asarray(sol["C_g"]) / unit_scale, expected, rtol=1e-10)
        np.testing.assert_allclose(model.pool_indicator @ sol["theta"], [.4, .8], atol=1e-14, rtol=0)
        np.testing.assert_allclose(sol["theta"], [.2, .2, .4, .4], atol=1e-14, rtol=0)
        assert float(sol["outlet_to_inlet_volume_flow"]) == pytest.approx(sqrt(2), rel=1e-10)
        assert sol["converged"]
    with pytest.raises(ValueError, match="sum"):
        cstr_steady_state(model, params, jnp.array([1., 0.]), **settings, gas_basis="concentration_mol_m3")


def test_cold_start_recovers_after_an_incomplete_split_solve(expanding_reactor, monkeypatch):
    from circx.mkm.reactors import cstr_solver

    model, params, _, settings = expanding_reactor
    settings = dict(settings, n_iter_gas=1, gas_basis="partial_pressure_bar")
    inlet = np.array([1., 0.])
    with monkeypatch.context() as patch:
        patch.setattr(cstr_solver, "_cold_cstr_states", lambda *args: ())
        rejected = cstr_solver.cstr_steady_state(model, params, inlet, **settings)
        assert rejected["residual_gas_rel"] > 1e-6
        assert not rejected["converged"]
    recovered = cstr_solver.cstr_steady_state(model, params, inlet, **settings)
    assert recovered["converged"]
    np.testing.assert_allclose(recovered["C_g"], [sqrt(2) - 1, 2 - sqrt(2)], rtol=1e-10)
