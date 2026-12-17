"""TCAT can omit velocity at its compiler boundary. Preserve it across parallel fits."""

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from circx.mkm.reactors import tcat_fit as adapter


@pytest.fixture
def upstream(monkeypatch):
    registry = {"native": lambda *args, **kwargs: "native"}
    spoke = SimpleNamespace(AXIAL_SOLVERS=registry)

    def prepare(mech, reactor, run, dt, solver="native"):
        if run is not None:
            run.wait(timeout=3)
        keywords = {}
        if "compiler_velocity" in reactor:
            keywords["velocity"] = reactor["compiler_velocity"]
        return registry[solver](mech, None, None, {}, rate_basis="per-site", **keywords)

    spoke.prepare = prepare
    monkeypatch.setitem(sys.modules, "tcat_fit", SimpleNamespace(axial_fit=spoke))
    monkeypatch.setattr(
        adapter, "compile_axial_integrator", lambda *a, **kwargs: kwargs
    )
    return spoke


def test_names_hash_chemistry_and_velocity_and_preserve_calls(upstream):
    before = upstream.prepare
    adapter.register()
    registered = upstream.prepare
    adapter.register()
    assert upstream.prepare is registered
    assert registered(None, {}, None, 1) == "native"
    names = []
    for chemistry in ("equilibrium", "denominator-qss", "lump", "vanish"):
        for velocity in ("frozen", "psu-variable"):
            solver = adapter.solver_name(chemistry, velocity)
            names.append(solver)
            result = registered(None, {"velocity": velocity}, None, 1, solver)
            assert result == {
                "velocity": velocity,
                "chemistry": chemistry,
                "rate_basis": "per-site",
            }
    assert len(set(names)) == len(names)
    with pytest.raises(ValueError, match="conflicts with solver"):
        registered(None, {}, None, 1, solver=adapter.solver_name("lump", "frozen"))
    with pytest.raises(ValueError, match="after registering"):
        before(None, {}, None, 1, solver=adapter.solver_name("vanish", "psu-variable"))


def test_simultaneous_prepares_get_their_own_velocity(upstream):
    adapter.register()
    barrier = Barrier(2)

    def call(velocity):
        name = adapter.solver_name("denominator-qss", velocity)
        return upstream.prepare(None, {"velocity": velocity}, barrier, 0.002, name)[
            "velocity"
        ]

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert list(executor.map(call, ["psu-variable", "frozen"])) == [
            "psu-variable",
            "frozen",
        ]


def test_registry_conflict_fails_without_partial_install(upstream):
    name = adapter.solver_name("vanish", "frozen")
    before = dict(upstream.AXIAL_SOLVERS)
    original = upstream.prepare
    upstream.AXIAL_SOLVERS[name] = "other solver"
    with pytest.raises(ValueError, match="refusing to replace"):
        adapter.register()
    assert upstream.prepare is original
    assert upstream.AXIAL_SOLVERS == {**before, name: "other solver"}

@pytest.mark.parametrize("velocity", ["frozen", "psu-variable"])
def test_compiler_accepts_matching_keyword_only(upstream, velocity):
    adapter.register()
    solver = adapter.solver_name("equilibrium", velocity)
    reactor = {"velocity": velocity, "compiler_velocity": velocity}
    assert upstream.prepare(None, reactor, None, 1, solver)["velocity"] == velocity
    with pytest.raises(ValueError, match="disagrees"):
        upstream.prepare(None, dict(reactor, compiler_velocity="other"), None, 1, solver)
