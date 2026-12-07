"""Optional comparisons with local literature inputs, described in DATA-SOURCES.md."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from circx.thermo import shomate
from tests.benchmarks import vandv


def reference_file(variable):
    path = os.getenv(variable)
    if not path:
        pytest.fail(f"Set {variable} to the local reference file (see DATA-SOURCES.md).")
    return Path(path)


@pytest.fixture(scope="module")
def co2():
    return json.loads(reference_file("CIRCX_WEBBOOK_CO2").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def db():
    return shomate.load_shomate_db(reference_file("CIRCX_CU111_TABLE"))


def nist_cp(coeffs, T):
    """Reference NIST Shomate Cp(T) in J/(mol K)."""
    A, B, C, D, E = coeffs[:5]
    t = np.asarray(T, float) / 1000.0
    return A + B * t + C * t ** 2 + D * t ** 3 + E / t ** 2


def nist_h_minus_h298(coeffs, T):
    """Reference NIST Shomate H(T)-H(298.15) in kJ/mol."""
    A, B, C, D, E, F, G, H = coeffs
    t = np.asarray(T, float) / 1000.0
    return A * t + B * t ** 2 / 2 + C * t ** 3 / 3 + D * t ** 4 / 4 - E / t + F - H


def nist_s(coeffs, T):
    """Reference NIST Shomate absolute entropy S(T) in J/(mol K)."""
    A, B, C, D, E, F, G, H = coeffs
    t = np.asarray(T, float) / 1000.0
    return A * np.log(t) + B * t + C * t ** 2 / 2 + D * t ** 3 / 3 - E / (2 * t ** 2) + G


@pytest.mark.literature
def test_cp_at_298_matches_nist(co2):
    c = co2["coeffs"]
    got = float(shomate.shomate_Cp(298.15, c))
    ref = float(nist_cp(c, 298.15))
    vandv.assert_close(got, ref, rtol=1e-4, what="CO2 Cp(298.15) vs NIST Shomate")
    vandv.assert_close(got, 37.13, rtol=2e-3, what="CO2 Cp(298.15) ~ 37.13")


@pytest.mark.literature
def test_entropy_matches_nist_tabulated(co2):
    c = co2["coeffs"]
    got = float(shomate.shomate_S(298.15, c))
    vandv.assert_close(got, co2["S298_published"], rtol=2e-3,
                       what="CO2 S(298.15) vs the supplied WebBook reference")


@pytest.mark.literature
def test_enthalpy_H298_matches_nist_formula(co2):
    """Check the small rounding residual of the published polynomial at 298.15 K."""
    c = co2["coeffs"]
    got = float(shomate.shomate_H(298.15, c))       # kJ/mol
    ref = float(nist_h_minus_h298(c, 298.15))     # ~ -3e-3 kJ/mol (F rounding)
    vandv.assert_close(got, ref, rtol=1e-3, atol=1e-5,
                       what="CO2 (H-H298)(298.15) vs NIST formula")
    assert abs(got) < 1e-2, f"(H-H298)(298.15) should be ~0, got {got}"


@pytest.mark.literature
@pytest.mark.parametrize("T", [400.0, 600.0, 800.0, 1000.0, 1200.0])
def test_enthalpy_and_entropy_match_nist_over_range(co2, T):
    c = co2["coeffs"]
    vandv.assert_close(float(shomate.shomate_H(T, c)), float(nist_h_minus_h298(c, T)),
                       rtol=1e-4, atol=1e-4, what=f"CO2 H(T={T}) vs NIST Shomate")
    vandv.assert_close(float(shomate.shomate_S(T, c)), float(nist_s(c, T)),
                       rtol=1e-4, what=f"CO2 S(T={T}) vs NIST Shomate")


@pytest.mark.literature
@pytest.mark.parametrize("T", [400.0, 600.0, 800.0, 1200.0])
def test_cp_tracks_temperature(co2, T):
    """Detect regressions that evaluate the heat capacity at a fixed temperature."""
    c = co2["coeffs"]
    vandv.assert_close(float(shomate.shomate_Cp(T, c)), float(nist_cp(c, T)),
                       rtol=1e-3, what=f"CO2 Cp(T={T}) vs NIST Shomate")


# Cox, Wagman and Medvedev (1989), CODATA Key Values for Thermodynamics.
_CODATA_S298 = {"CO_g": 197.660, "CO2_g": 213.785, "H2_g": 130.680}

# Standard WGS reaction enthalpy at 298.15 K, ΔH°_rxn = ΣΔH°f(prod) − ΣΔH°f(reac)
#   CO + H2O ⇌ CO2 + H2 :  (−393.51 + 0) − (−110.53 − 241.83) = −41.15 kJ/mol.
# Independent literature constant (CODATA formation enthalpies), used only to
# anchor the reaction enthalpy at 298.15 K. Its temperature dependence comes
# from the heat-capacity integral and the entropies under test.
_WGS_DH298_KJ = -41.15
_R_JMOLK = 8.314


def _wgs_keq_from_db(T, db):
    """End-to-end WGS K_eq(T) from the supplied Grabow Shomate DB via the
    circx code path (``shomate_S`` for entropy, ``shomate_H`` for the thermal
    enthalpy correction), anchored by the literature ΔH°_298."""
    from circx.thermo.shomate import shomate_S, shomate_H
    stoich = {"CO2_g": 1.0, "H2_g": 1.0, "CO_g": -1.0, "H2O_g": -1.0}
    dS = sum(n * float(shomate_S(T, db[s])) for s, n in stoich.items())      # J/mol/K
    dH_th = sum(n * float(shomate_H(T, db[s])) for s, n in stoich.items())   # kJ/mol
    dH = _WGS_DH298_KJ + dH_th                                               # kJ/mol
    dG = dH * 1e3 - T * dS                                                   # J/mol
    return float(np.exp(-dG / (_R_JMOLK * T)))


def _wgs_keq_callaghan(T):
    """Literature WGS equilibrium constant from Callaghan (2006) / Twigg fit.
        Z = 1000/T − 1
        K = exp[ Z(Z(0.63508 − 0.29353 Z) + 4.1778) + 0.31688 ]
    """
    Z = 1000.0 / T - 1.0
    return float(np.exp(Z * (Z * (0.63508 - 0.29353 * Z) + 4.1778) + 0.31688))


@pytest.mark.verification
@pytest.mark.literature
@pytest.mark.parametrize("sp", ["CO_g", "CO2_g", "H2_g"])
def test_grabow_gas_entropy_matches_codata(sp, db):
    """Compare the corrected gas entropy with the independent CODATA value."""
    from circx.thermo.shomate import shomate_S
    S = float(shomate_S(298.15, db[sp]))
    vandv.assert_close(S, _CODATA_S298[sp], rtol=2e-4,
                       what=f"Grabow {sp} S°(298.15) vs CODATA")


@pytest.mark.oracle
@pytest.mark.literature
@pytest.mark.parametrize("T", [523.0, 600.0, 650.0, 700.0])
def test_grabow_wgs_keq_matches_literature(T, db):
    """Compare the water-gas-shift equilibrium constant with the Callaghan fit."""
    keq = _wgs_keq_from_db(T, db)
    ref = _wgs_keq_callaghan(T)
    vandv.assert_close(keq, ref, rtol=0.06,
                       what=f"Grabow end-to-end WGS K_eq(T={T}) vs Callaghan 2006")


@pytest.mark.metamorphic
def test_grabow_wgs_keq_not_pre_fix_inflated(db):
    """Detect the former gas-entropy offset that inflated K_eq at 523 K."""
    T = 523.0
    keq = _wgs_keq_from_db(T, db)
    ref = _wgs_keq_callaghan(T)
    inflated = 1.74 * ref
    assert keq < 0.90 * inflated, (
        f"WGS K_eq(523)={keq:.2f} is still near the pre-fix inflated "
        f"{inflated:.2f} (entropy correction missing/regressed)")
