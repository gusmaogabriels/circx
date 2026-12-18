"""Small analytic controls that do not require any TCAT packages."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from examples.tcat.bed_example.diagnostics import co2_response, transport_numbers


def test_public_input_inventory():
    directory = Path(__file__).resolve().parents[1] / "examples/tcat/inputs"
    spec = directory / "model-spec-co-ox-axial-tst.json"
    assert {p.name for p in directory.iterdir() if not p.name.startswith(".")} == {
        "LICENSE",
        spec.name,
    }
    assert hashlib.sha256(spec.read_bytes()).hexdigest() == (
        "306b800fd7344c26ebda1315ea128470ddc493cd9b7561188817d5361d880349"
    )


def test_half_step_transport_scaling():
    bed = SimpleNamespace(
        length_m=1, void_fraction=0.5, site_density_mol_per_kg=0.1, bulk_density_kg_per_m3=2
    )
    grid = SimpleNamespace(spacing=lambda length: length / 4)
    ops = dict(
        void_fraction=0.5,
        superficial_velocity=0.25,
        concentration_total=10,
        dt=0.1,
        dispersion=[0.125, 0.25],
        species=["A", "B"],
    )
    g = transport_numbers(bed, grid, ops)
    assert g["courant_half"] == pytest.approx(0.1)
    assert g["inventory_ratio"] == pytest.approx(0.04)
    np.testing.assert_allclose(g["fourier_half"], [0.1, 0.2])
    np.testing.assert_allclose(g["peclet_cell"], [1, 0.5])
    half = transport_numbers(bed, grid, dict(ops, dt=0.05))
    np.testing.assert_allclose(half["peclet_cell"], g["peclet_cell"])
    np.testing.assert_allclose(half["fourier_half"], g["fourier_half"] / 2)
    with pytest.raises(ValueError, match="dispersion"):
        transport_numbers(bed, grid, dict(ops, dispersion=[0, 1]))


def test_isolated_reversible_uptake():
    # A clean surface with CO2 adsorption and desorption only. Eliminating
    # adsorbed CO2 gives a load of 0.5 * 12 / (1 + 2) = 2.
    k = [0, 0, 0, 0, 1, 0, 0, 2, 12]
    assert co2_response(k, 1, 0.5, coupled=False) == pytest.approx((2, -1))
    assert co2_response(k, 1, 0.5, coupled=True) == pytest.approx((2, 1 / 3))
    with pytest.raises(ValueError, match="K3"):
        co2_response(np.zeros(9), 1, 0.5, coupled=True)


def test_finite_oxygen_bracket():
    # At z=1/2 and K3=1, oxygen storage is 2/7 per site.
    # k2=2 and gas oxygen 1/4 after uptake give z² + z/2 = 1/2.
    k = [0, 0, 2, 0, 1, 0, 0, 0, 1]
    load, slope = co2_response(k, 1., 0.5, coupled=True, oxygen=0.25 + 1/7)
    assert load == pytest.approx(2/7, abs=1e-14)
    assert slope == pytest.approx(7/9, abs=1e-14)
