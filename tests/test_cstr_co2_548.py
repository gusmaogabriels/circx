"""Compare the experimental fixed-pressure CSTR solver with a positive 80-digit reference.

The fixture uses the archived enthalpy-only kinetics. It tests a steady-state
prediction at 548 K and 75 bar, with residence time based on inlet volume flow.
"""
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.oracle
def test_enthalpy_only_co2_cstr_at_548_k():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from circx.mkm.pssh import pssh
    from circx.mkm.reactors.cstr_solver import cstr_steady_state

    path = Path(__file__).resolve().parents[1] / "examples/validation/cstr_co2_548.json"
    data = json.loads(path.read_text())
    cond = data["conditions"]
    temperature = cond["temperature_K"]
    pressure = cond["pressure_bar"]
    labels = [s + "_g" for s in data["gas_species"]] + [s + "_s" for s in data["surface_species"]]
    model = pssh(jnp.asarray(data["stoichiometry"], dtype=jnp.float64), labels, fnormalized=False)
    logk = (jnp.log(jnp.asarray(data["prefactors"], dtype=jnp.float64))
            - jnp.asarray(data["activation_kJ_per_mol"]) / (cond["arrhenius_gas_constant_kJ_per_mol_K"] * temperature))
    inlet = np.array(cond["inlet_mole_weights"])
    inlet = inlet / inlet.sum() * pressure
    tau = cond["inlet_volume_residence_time_s"]
    volume = cond["volume_m3"]
    sites = cond["sites_per_g"] * cond["catalyst_g"]
    sol = cstr_steady_state(
        model, [logk], inlet, tau=tau, W_cat=cond["catalyst_g"], T=temperature,
        P=pressure * 1e5, rhoa=cond["sites_per_g"], NA=cond["avogadro_per_mol"],
        V=volume, n_iter_pssh=50, n_iter_gas=30, gas_basis="partial_pressure_bar", tol=1e-5,
    )

    actual_pressure = np.asarray(sol["C_g"])
    theta = np.asarray(sol["theta"])
    assert sol["converged"], (sol["residual_gas_rel"], sol["residual_surface_componentwise"])
    assert np.all(actual_pressure > 0) and np.all(theta > 0)
    assert actual_pressure.sum() == pytest.approx(pressure, rel=0, abs=1e-12)
    assert abs(theta.sum() - cond["site_capacity"]) < 1e-12
    assert sol["residual_pssh"] < 2e-3
    assert sol["residual_surface_componentwise"] < 1e-8
    np.testing.assert_allclose(actual_pressure, data["reference"]["outlet_partial_pressures_bar"], rtol=1e-7, atol=0)
    np.testing.assert_allclose(theta, data["reference"]["coverages"], rtol=1e-6, atol=0)

    # Independently compare the flow imbalance and the catalyst production in mol/s.
    q_in = volume / tau
    q_out = q_in * float(sol["outlet_to_inlet_volume_flow"])
    transport = (q_in * inlet - q_out * actual_pressure) * 1e5 / (cond["ideal_gas_constant_J_per_mol_K"] * temperature)
    production = sites / cond["avogadro_per_mol"] * np.asarray(sol["gas_rates"])
    scale = max(np.max(abs(transport)), np.max(abs(production)))
    assert np.max(abs(transport + production)) / scale < 1e-5
