"""Examples and failure controls for the repository's dimensional check."""
import pytest
from sympy import Matrix

from circx.units import UnitMismatch, dimension, pi_basis


# A diffusion experiment in a slab. Entries are powers of length and time.
UNITS = {"x": (1, 0), "t": (0, 1), "D": (2, -1), "signal": (0, 0)}


def test_diffusion_equation_and_pi_basis():
    assert dimension("x/sqrt(D*t)", UNITS) == Matrix([0, 0])
    assert dimension("D * x**(-2)", UNITS) == Matrix([0, -1])
    assert dimension("x**(1/2)", UNITS) == Matrix(["1/2", 0])
    basis = pi_basis(["D", "t", "x"], UNITS, [{"D": 1, "t": 1, "x": -2}])
    assert (basis["rank"], basis["nullity"]) == (2, 1)
    computed = pi_basis(["D", "t", "x"], UNITS)
    assert pi_basis(computed["columns"], UNITS, computed["groups"]) == computed


def test_fractional_dimension_and_limiting_ranks():
    assert pi_basis(["root"], {"root": ["1/2"]})["dimension_matrix"] == [["1/2"]]
    assert pi_basis(["x", "t"], UNITS, [])["nullity"] == 0
    assert pi_basis(["signal"], UNITS)["groups"] == [{"signal": 1}]


@pytest.mark.parametrize("expr", ["x+t", "log(t)", "exp(x/sqrt(D))"])
def test_rejects_invalid_dimensions(expr):
    with pytest.raises(UnitMismatch):
        dimension(expr, UNITS)


@pytest.mark.parametrize("expr", ["missing*t", "x**t", "x.__class__", "sqrt(x, t)"])
def test_invalid_syntax_does_not_count_as_dimensional_evidence(expr):
    with pytest.raises(ValueError) as error:
        dimension(expr, UNITS)
    assert not isinstance(error.value, UnitMismatch)


def test_rejects_incomplete_dependent_and_dimensioned_groups():
    names = ["D", "t", "x"]
    group = {"D": 1, "t": 1, "x": -2}
    with pytest.raises(ValueError, match="incomplete"):
        pi_basis(names, UNITS, [])
    with pytest.raises(ValueError, match="dependent"):
        pi_basis(names, UNITS, [group, group])
    with pytest.raises(UnitMismatch):
        pi_basis(names, UNITS, [{"x": 1}])


def test_diffusion_profile_in_two_unit_systems():
    # The exact semi-infinite diffusion solution at fixed surface concentration.
    from math import erfc, sqrt
    def profile(distance, diffusivity, time):
        return [erfc(x / (2 * sqrt(diffusivity * time))) for x in distance]

    metres_seconds = profile([0, 0.01, 0.02], 1e-5, 10)
    cm_minutes = profile([0, 1, 2], 6, 1 / 6)
    assert cm_minutes == pytest.approx(metres_seconds, abs=1e-14, rel=0)
    assert metres_seconds[-1] == pytest.approx(0.15729920705)
