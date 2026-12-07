"""Check the Shomate evaluator with analytic data and a Cu(111) surface mode."""
from importlib.resources import files
import math

import pytest
from scipy.constants import Boltzmann, Planck, R, speed_of_light
from scipy.integrate import quad

from circx.thermo import shomate


# A constructed row with every coefficient active. At 1000 K the reduced
# temperature is one, giving exact integration constants in both comparisons.
COEFFICIENTS = [21.0, 8.0, -3.0, 2.0, 0.25, -4.0, 16.0, 7.0]


def heat_capacity(temperature):
    t = temperature / 1000.0
    return 21.0 + 8.0*t - 3.0*t**2 + 2.0*t**3 + 0.25/t**2


@pytest.mark.verification
@pytest.mark.parametrize("temperature", [298.15, 400.0, 600.0, 800.0, 1000.0, 1200.0])
def test_shomate_integrals(temperature):
    enthalpy = 13.25 + quad(heat_capacity, 1000.0, temperature)[0] / 1000.0
    entropy = (8.0 - 1.5 + 2.0/3.0 - 0.125 + 16.0
               + quad(lambda temp: heat_capacity(temp) / temp, 1000.0, temperature)[0])
    assert float(shomate.shomate_Cp(temperature, COEFFICIENTS)) == pytest.approx(heat_capacity(temperature))
    assert float(shomate.shomate_H(temperature, COEFFICIENTS)) == pytest.approx(enthalpy, abs=1e-9)
    assert float(shomate.shomate_S(temperature, COEFFICIENTS)) == pytest.approx(entropy, abs=1e-8)


@pytest.mark.literature
@pytest.mark.parametrize("temperature", [300.0, 500.0, 750.0, 1000.0, 1200.0])
def test_adsorbed_oxygen_heat_capacity(temperature):
    # The Cu(111) O2* heat-capacity check uses a single 649 cm^-1 mode.
    path = files("circx").joinpath("data", "shomate", "gusmao_cu111_surface.json")
    coeffs = shomate.load_shomate_db(path)["O2*_Cu_111"]
    x = Planck * speed_of_light * 100 * 649.0 / (Boltzmann * temperature)
    expected = R * x**2 * math.exp(-x) / math.expm1(-x)**2
    assert float(shomate.shomate_Cp(temperature, coeffs)) == pytest.approx(expected, rel=0.02)
