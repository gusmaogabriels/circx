"""The appendix's passive carbon switch, checked on each instrument's acquisition grid."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from circx.mkm.model import model
from circx.mkm.reactors.cstr_solver import ssitka_response
from examples.validation.e1_500k.reduced_reference import STOICH


DATA = Path(__file__).with_name("data")


@pytest.mark.verification
def test_harrick_replay_matches_archived_source_files():
    cell = json.loads((DATA / "harrick_cell.json").read_text())
    results = DATA.parents[2] / cell["source"]
    for name, expected in cell["source_sha256"].items():
        assert hashlib.sha256((results / name).read_bytes()).hexdigest() == expected, name


@pytest.mark.verification
def test_harrick_carbon_path_and_recorded_exposures():
    jax.config.update("jax_enable_x64", True)
    cell = json.loads((DATA / "harrick_cell.json").read_text())
    gas, surface = np.array(cell["gas"]), np.array(cell["coverages"])
    params = cell["generating_parameters"]
    tau = np.exp(params["ln_gas_residence_s"])
    ir_gain = np.exp(params["ln_IR_gain"])
    site_time = 12.0  # site inventory / inlet molar flow, in seconds
    flow_out = 1 - 0.5 * 0.2 / 2  # equimolar feed, 20% CO conversion

    stoich = jnp.asarray(np.stack((STOICH, -STOICH), axis=-1).reshape(6, 6))
    mechanism = model(stoich)
    mechanism.nobs = 3
    mechanism.sps = ["CO_g", "O2_g", "CO2_g", "*_s", "CO*_s", "O*_s"]
    kinetics = [jnp.log(jnp.asarray(cell["directed_rate_constants"]))]
    rates = mechanism.r(kinetics, [jnp.asarray(np.r_[gas, surface]), jnp.float64(500)])
    np.testing.assert_allclose(rates, cell["steady_directional_rates"], rtol=1e-12, atol=0)
    transfer = ssitka_response(mechanism, kinetics, jnp.asarray(surface), jnp.asarray(gas),
                               500.0, 1e5, t_eval=jnp.array([0.0, 1.0]), tracer_element="C")
    indices = [0, 4, 2]  # CO gas, adsorbed CO, CO2 gas
    matrix = np.asarray(transfer["R"])[np.ix_(indices, indices)].copy()
    matrix[[0, 2], :] *= site_time / (tau * flow_out)
    matrix[[0, 2], [0, 2]] -= 1 / tau
    feed = np.array([0.5 / (tau * flow_out * gas[0]), 0, 0])
    np.testing.assert_allclose(matrix @ np.ones(3) + feed, 0, atol=1e-14)

    # Propagate the three labeled fractions and their integrals from the
    # switch. The last coordinate is constant, supplying the labeled feed.
    augmented = np.zeros((7, 7))
    augmented[:3, :3], augmented[:3, -1] = matrix, feed
    augmented[3:6, :3] = np.eye(3)

    def state(t):
        return expm(augmented * max(t, 0.0))[:, -1]

    path = np.loadtxt(DATA / "harrick_path.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(path[:, 0], np.arange(241))
    np.testing.assert_allclose([state(t)[:3] for t in path[:, 0]], path[:, 1:],
                               atol=2e-10, rtol=0)

    def average(end, width):
        return (state(end)[3:6] - state(end - width)[3:6]) / width

    def inert_integral(t):
        t = max(t, 0.0)
        return t + tau * np.expm1(-t / tau)

    with (DATA / "harrick_signals.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert Counter(row["channel"] for row in rows) == {
        "GC_CO": 5, "GC_CO2": 5, "MS29": 60, "MS45": 60,
        "IR12": 11, "IR13": 11, "inert": 89, "IR_standard": 1,
    }
    for row in rows:
        name = row["channel"]
        end, width = float(row["end_s"]), float(row["exposure_s"])
        if name in ("GC_CO", "GC_CO2"):
            prediction = gas[0 if name == "GC_CO" else 2]
        elif name in ("MS29", "MS45"):
            label = average(end - params["MS_delay_s"], width)[[0, 2]]
            fragments = [1, 0.12] if name == "MS29" else [0.015, 0.88]
            prediction = (gas[[0, 2]] * label) @ fragments
        elif name in ("IR12", "IR13"):
            label = average(end, width)[1]
            bands = [1, 0.075] if name == "IR12" else [0.055, 0.93]
            prediction = ir_gain * surface[1] * np.dot([1 - label, label], bands)
        elif name == "inert":
            t = end - params["MS_delay_s"]
            prediction = (inert_integral(t) - inert_integral(t - width)) / width
        else:
            assert name == "IR_standard"
            prediction = ir_gain
        assert prediction == pytest.approx(float(row["noise_free"]), abs=2e-9, rel=0), row
