"""Check the recorded benchmark results against their committed correctness ledger.

Run `python benchmarks/check_drift.py` to inspect drift. After review,
`python benchmarks/make_manifest.py` rewrites the baseline.
"""
import json
from pathlib import Path
import shutil

import pytest

import check_drift
from make_manifest import RESULTS


@pytest.mark.literature
def test_results_match_committed_ledger():
    assert check_drift.main() == 0


@pytest.fixture
def results_copy(tmp_path):
    return Path(shutil.copytree(RESULTS, tmp_path / "results"))


@pytest.mark.parametrize("report", [
    "co2_hydrogenation_pfr.json",
    "ethylene_epoxidation_pfr.json",
    "standard_dae_results.json",
    "pfr_certify_co2.json",
    "pfr_certify_ethylene.json",
])
def test_missing_required_report_fails(results_copy, report, capsys):
    (results_copy / report).unlink()
    assert check_drift.main(results_copy) == 2
    assert report in capsys.readouterr().out


def test_new_metric_allowed_but_removed_historical_metric_fails(results_copy, capsys):
    report = results_copy / "co2_hydrogenation_pfr.json"
    data = json.loads(report.read_text())
    conversions = data["results"]["ccspax"]["conversions"]
    conversions["new_species"] = 0.5
    report.write_text(json.dumps(data))
    assert check_drift.main(results_copy) == 0
    assert "+ mkm.co2_hydrogenation_pfr.ccspax.conv.new_species" in capsys.readouterr().out

    del conversions["CO2"]
    report.write_text(json.dumps(data))
    assert check_drift.main(results_copy) == 1
    assert "- mkm.co2_hydrogenation_pfr.ccspax.conv.CO2" in capsys.readouterr().out


@pytest.mark.literature
def test_ledger_covers_headline_numbers():
    """Pin the paper's headline results even when the ledger is regenerated."""
    man = json.loads((Path(RESULTS) / "MANIFEST.json").read_text())
    co2 = man["mkm"]["co2_hydrogenation_pfr"]["ccspax"]["conv"]
    eth = man["mkm"]["ethylene_epoxidation_pfr"]["ccspax"]["conv"]
    # CO2 certified outlet on the CO*-poisoned branch
    assert abs(co2["CO2"] - 0.4642) < 5e-3, f"CO2 conversion ledger moved: {co2['CO2']}"
    assert abs(co2["CO"] - 1.0) < 5e-3, f"CO conversion ledger moved: {co2['CO']}"
    # ethylene conversion
    assert abs(eth["C2H4"] - 0.353) < 5e-3, f"C2H4 conversion ledger moved: {eth['C2H4']}"
    # independent CO2 certification agreement recorded
    assert man["certify"]["co2"]["max_diff_vs_ccspax"] < 2e-2


@pytest.mark.parametrize("species", ["CO2", "new_species"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_conversion_fails(results_copy, capsys, species, value):
    report = results_copy / "co2_hydrogenation_pfr.json"
    data = json.loads(report.read_text())
    data["results"]["ccspax"]["conversions"][species] = value
    report.write_text(json.dumps(data))
    assert check_drift.main(results_copy) == 1
    assert "non-finite measurement" in capsys.readouterr().out


@pytest.mark.parametrize("value", [False, None])
def test_certification_convergence_fails(results_copy, capsys, value):
    report = results_copy / "pfr_certify_co2.json"
    data = json.loads(report.read_text())
    data["rk4_converged"] = value
    report.write_text(json.dumps(data))
    assert check_drift.main(results_copy) == 1
    assert "certify.co2.rk4_converged" in capsys.readouterr().out


@pytest.mark.parametrize("remove", [True, False], ids=["removed", "shifted"])
def test_independent_reference_drift_fails(results_copy, capsys, remove):
    report = results_copy / "pfr_certify_co2.json"
    data = json.loads(report.read_text())
    if remove:
        del data["rk4_reference"]
    else:
        data["rk4_reference"]["CO2"] += 0.1
    report.write_text(json.dumps(data))
    assert check_drift.main(results_copy) == 1
    assert "certify.co2.rk4_reference.CO2" in capsys.readouterr().out


@pytest.mark.parametrize(("current", "drift"), [(0.0, False), (1e-24, True)])
def test_zero_residual_uses_exact_comparison(current, drift):
    assert check_drift._drift("pssh", 0.0, current)[0] is drift
