"""Explicit integration suite. Install examples/tcat/requirements.txt first."""

import jax.numpy as jnp
import numpy as np
import pytest
from tcat_fit import axial_fit

from examples.tcat.bed_example import bridge
from examples.tcat.bed_example.tcat_declared import compile_axial_integrator, first_failure
from examples.tcat.run import experiment as make_experiment, switch_operators


@pytest.fixture(scope="module")
def experiment():
    return make_experiment()


def test_no_overwrite_or_leak():
    original = axial_fit.AXIAL_SOLVERS.copy()
    prepare = axial_fit.prepare
    with (
        pytest.raises(ValueError, match="velocity differs"),
        bridge.registered("frozen", scaled=True) as key,
    ):
        with (
            pytest.raises(RuntimeError, match="already registered"),
            bridge.registered("frozen", scaled=True),
        ):
            pytest.fail("collision")
        axial_fit.AXIAL_SOLVERS[key](
            None, None, None, None, velocity="psu-variable", rate_basis="per-site"
        )
    assert original == axial_fit.AXIAL_SOLVERS
    assert prepare is axial_fit.prepare


@pytest.mark.parametrize("velocity", ["frozen", "psu-variable"])
def test_prepare_honors_configuration(experiment, velocity):
    from tcat_kinetics import mechanism

    mech, run = experiment
    registry = axial_fit.AXIAL_SOLVERS.copy()
    original = axial_fit.prepare
    config = dict(mechanism.spec_reactor(mech), velocity=velocity, convection="upwind1")
    for scaled in [False, True]:
        ready = bridge.prepare(mech, config, run, 0.004, scaled=scaled)
        assert ready.integrate.contract["chemistry"] == (
            "coox-scaled" if scaled else "coox-inventory"
        )
        assert ready.integrate.contract["rate_basis"] == config["rate_basis"]
        assert axial_fit.AXIAL_SOLVERS == registry
        assert axial_fit.prepare is original


def switch(experiment, stencil):
    from tcat_kinetics import axial

    mech, run = experiment
    grid, ops = switch_operators(experiment, stencil)
    integrate, outlet = compile_axial_integrator(
        mech,
        run.bed,
        grid,
        ops,
        velocity="psu-variable",
        rate_basis="per-site",
    )
    total = ops["concentration_total"]
    inlet = jnp.zeros((200, 3)).at[:, 1].set(0.18 * total).at[100:, 0].set(0.045 * total)
    theta, empty = axial.clean_bed(mech, grid)
    return integrate, outlet, total, inlet, theta, empty


@pytest.mark.parametrize("stencil", ["upwind1", "centred"])
def test_coox_switch_empty_and_prefilled(experiment, stencil):
    integrate, outlet, total, inlet, theta, empty = switch(experiment, stencil)
    moderate = 10 ** jnp.array([1.1, -4.7, 1.1, -4.7, 5.8, 5.7, -18.1, 5.7, 11.5])
    for k in (jnp.ones(9), moderate):
        for c in (empty, jnp.broadcast_to(inlet[0], empty.shape)):
            field, surface, worst, diag = integrate.with_diagnostics(k, inlet, theta, c)
            assert first_failure(diag) is None
            assert worst <= 1e-10
            assert diag["endpoint_domain"].all() and diag["endpoint_qe_within_bounds"].all()
            np.testing.assert_array_equal(field[0], c)
            np.testing.assert_array_equal(surface[0], theta)
            np.testing.assert_allclose(
                outlet.all(k, inlet, theta, c), field[:, -1] / total, rtol=1e-9, atol=1e-13
            )


def test_upwind2_rejects_before_chemistry_for_clean_bed(experiment):
    integrate, _, _, inlet, theta, empty = switch(experiment, "upwind2")
    for k in (jnp.ones(9), 10 ** jnp.array([1.1, -4.7, 1.1, -4.7, 5.8, 5.7, -18.1, 5.7, 11.5])):
        _, _, worst, checks = integrate.with_diagnostics(k, inlet[:4], theta, empty)
        assert np.isinf(worst)
        assert first_failure(checks) == (1, "first_cn_domain")


@pytest.mark.parametrize("coupled", [False, True])
def test_local_load_against_implicit_derivative(experiment, coupled):
    import jax
    from tcat_fit.joint import default_start
    from tcat_kinetics import thermo_model
    from examples.tcat.bed_example.diagnostics import co2_response, transport_numbers

    mech, run = experiment
    grid, ops = switch_operators(experiment, "upwind1")
    groups = transport_numbers(run.bed, grid, ops)
    total, rho = ops["concentration_total"], groups["inventory_ratio"]
    np.testing.assert_allclose(groups["courant_half"], 0.361105, rtol=1e-5)
    np.testing.assert_allclose(groups["peclet_cell"], [2.0764, 1.59621, 2.62876], rtol=1e-5)
    model = thermo_model.build_from_spec(mech, [run])
    k = 10.0 ** model.log10_constants(default_start(model), run.temperature_K, model.gas_terms[0])
    h = ops["dt"]
    load, slope = co2_response(k, h, rho, coupled=coupled)
    assert load > 1 and (slope > 0) == coupled
    integrate, *_ = switch(experiment, "upwind1")
    node = integrate.inventory_node if coupled else integrate.node

    def probe(y):
        gas = total * jnp.array([0.0, 0.18, y])
        result = node.step(gas, jnp.zeros(4), k, h, rho * total, 1.0)
        out = result["gas" if coupled else "gas_if_inventory_updated"]
        return out[2] / total, result["certificate"]["valid"]

    (base, valid), grad = jax.value_and_grad(probe, has_aux=True)(0.0)
    assert valid and abs(float(base)) < 1e-14
    np.testing.assert_allclose(grad, slope, rtol=1e-7, atol=1e-11)
    perturbed, valid = probe(1e-10)
    assert valid and bool(perturbed > 0) == coupled


def test_limited_reactor_reuses_compiled_trajectory(experiment):
    """Exercise the same executable at two rate vectors and initial fills."""
    import jax

    mech, run = experiment
    grid, ops = switch_operators(experiment, "upwind2")
    # The limited flux never needs a precomputed dense matrix.
    reduced = {k: v for k, v in ops.items() if k not in ("P_half", "q_half", "gradient")}
    solve, outlet = compile_axial_integrator(
        mech, run.bed, grid, reduced, velocity="psu-variable", rate_basis="per-site", limited=True
    )
    assert solve.contract["transport_substeps"] == 3
    from tcat_kinetics import axial

    inlet = (
        jnp.zeros((200, 3)).at[:, 1].set(0.18).at[100:, 0].set(0.045) * ops["concentration_total"]
    )
    theta, start = map(jnp.asarray, axial.clean_bed(mech, grid))
    k1 = jnp.ones(9)
    k2 = 10.0 ** jnp.array([1.1, -4.7, 1.1, -4.7, 5.8, 5.7, -18.1, 5.7, 11.5])
    compiled = solve.with_diagnostics.lower(k1, inlet, theta, start).compile()
    for k in (k1, k2):
        for x in (start, jnp.broadcast_to(inlet[0], start.shape)):
            with jax.transfer_guard("disallow"):
                field, surface, worst, diagnostics = jax.block_until_ready(
                    compiled(k, inlet, theta, x)
                )
            assert diagnostics["trajectory_valid"] and first_failure(diagnostics) is None
            assert worst < 1e-10 and field.min() >= 0 and surface.min() >= 0
            assert jnp.max(field @ jnp.array([2.0, 1.0, 1.0])) < ops["concentration_total"]
            assert jnp.max(surface.sum(-1)) <= 1
    np.testing.assert_allclose(
        jax.jit(outlet.all)(k2, inlet, theta, x),
        field[:, -1] / ops["concentration_total"],
        atol=1e-11,
    )


@pytest.mark.parametrize(
    "limited,smooth", [(False, False), (True, False), (True, True), (True, "smooth_upwind2")],
    ids=["upwind1", "limited", "smooth_muscl", "smooth_upwind2"],
)
def test_synthetic_parameter_recovery(experiment, limited, smooth):
    """Run both derivative audits and fit the same data in both unit systems."""
    from examples.tcat.run import fit

    fit(experiment, limited=limited, smooth=smooth)


def test_real_registry_velocity(experiment, monkeypatch):
    from circx.mkm.reactors import tcat_fit
    from tcat_kinetics import mechanism

    mech, run = experiment
    monkeypatch.setattr(axial_fit, "AXIAL_SOLVERS", axial_fit.AXIAL_SOLVERS.copy())
    monkeypatch.setattr(axial_fit, "prepare", axial_fit.prepare)
    calls = []
    compile_original = tcat_fit.compile_axial_integrator

    def record(*args, **kwargs):
        calls.append(kwargs["velocity"])
        return compile_original(*args, **kwargs)

    monkeypatch.setattr(tcat_fit, "compile_axial_integrator", record)
    tcat_fit.register()
    for velocity in ("frozen", "psu-variable"):
        config = dict(mechanism.spec_reactor(mech), velocity=velocity, convection="upwind2")
        name = tcat_fit.solver_name("equilibrium", velocity)
        ready = axial_fit.prepare(mech, config, run, 0.004, solver=name)
        assert ready.integrate.contract["chemistry"] == "equilibrium"
        assert calls.pop() == velocity

def test_smooth_upwind2_public_switch(experiment):
    from tcat_fit.joint import default_start
    from tcat_kinetics import axial, thermo_model

    mech, run = experiment
    grid, ops = switch_operators(experiment, "upwind2")
    solve, _ = compile_axial_integrator(
        mech, run.bed, grid, ops, velocity="psu-variable", rate_basis="per-site",
        limited=True, smooth="smooth_upwind2",
    )
    assert solve.contract["operator"].startswith("smooth-upwind2-")
    model = thermo_model.build_from_spec(mech, [run])
    neutral = 10.0 ** model.log10_constants(
        jnp.asarray(default_start(model)), run.temperature_K, model.gas_terms[0]
    )
    total = ops["concentration_total"]
    inlet = jnp.zeros((200, 3)).at[:, 1].set(.18 * total).at[100:, 0].set(.045 * total)
    theta, empty = axial.clean_bed(mech, grid)
    moderate = 10.0 ** jnp.array([1.1, -4.7, 1.1, -4.7, 5.8, 5.7, -18.1, 5.7, 11.5])
    for k in (jnp.ones(9), moderate, neutral):
        for start in (empty, jnp.broadcast_to(inlet[0], empty.shape)):
            gas, surface, residual, diag = solve.with_diagnostics(k, inlet, theta, start)
            assert first_failure(diag) is None and residual <= 1e-10
            assert diag["endpoint_qe_within_bounds"].all()
            assert gas.min() >= 0 and surface.min() >= 0
            assert jnp.max(gas @ jnp.array([2., 1., 1.])) < total
            assert jnp.max(surface.sum(axis=-1)) <= 1.


@pytest.mark.parametrize("stencil", ["upwind1", "centred", "upwind2"])
def test_installed_dissociation_switch(experiment, stencil):
    """Exercise the installed default on the complete synthetic gas switch."""
    from circx.mkm.reactors.tcat_declared import compile_axial_integrator as installed
    from tcat_kinetics import axial

    mech, run = experiment
    grid, ops = switch_operators(experiment, stencil)
    args = (mech, run.bed, grid, ops)
    solve, _ = installed(*args, rate_basis="per-site")
    assert solve.contract["transport"] == "smooth_" + stencil
    total = ops["concentration_total"]
    inlet = jnp.zeros((200, 3)).at[:, 1].set(.18 * total).at[100:, 0].set(.045 * total)
    theta, empty = axial.clean_bed(mech, grid)
    moderate = 10.0 ** jnp.array([1.1, -4.7, 1.1, -4.7, 5.8, 5.7, -18.1, 5.7, 11.5])
    if stencil == "upwind2":
        cn, _ = installed(*args, rate_basis="per-site", scheme="cn")
        assert jnp.isinf(cn(jnp.ones(9), inlet[:4], theta, empty)[2])
        reference, _ = compile_axial_integrator(
            *args, rate_basis="per-site", limited=True, smooth="smooth_upwind2"
        )
    for k in (jnp.ones(9), moderate):
        for start in (empty, jnp.broadcast_to(inlet[0], empty.shape)):
            gas, surface, residual, diag = solve.with_diagnostics(k, inlet, theta, start)
            assert diag["trajectory_valid"] and residual <= 1e-10
            assert diag["endpoint_qe_within_bounds"].all() and diag["endpoint_domain"].all()
            assert diag["first_transport_domain"].all() and diag["second_transport_domain"].all()
            np.testing.assert_array_equal(gas[0], start)
            np.testing.assert_array_equal(surface[0], theta)
            if stencil == "upwind2":
                g, s, _ = reference(k, inlet, theta, start)
                np.testing.assert_allclose(gas / total, g / total, atol=1e-9, rtol=0)
                np.testing.assert_allclose(surface, s, atol=1e-9, rtol=0)


def test_low_carrier_feed(experiment):
    from circx.mkm.reactors.tcat_declared import compile_axial_integrator as installed
    from tcat_kinetics import axial

    mech, run = experiment
    grid, _ = switch_operators(experiment, "upwind2")
    ops = axial.build_operators(
        mech, run.bed, grid, temperature_K=run.temperature_K, pressure_Pa=107400.,
        feed_mol_frac={"CO": .2, "O2": .18, "CO2": 0.}, total_flow_m3_s=110e-6/60,
        carrier="He", tracer="Ar", injector_fraction=.5, injector_species="CO", dt=.004,
    )
    assert ops["inert_feed_fraction"] == pytest.approx(.42)
    inlet = jnp.broadcast_to(jnp.array([.2, .18, 0.]) * ops["concentration_total"], (10, 3))
    args = (jnp.ones(mech.n_slots), inlet, *axial.clean_bed(mech, grid))
    solve, _ = installed(mech, run.bed, grid, ops, rate_basis="per-site")
    assert solve(*args)[2] <= 1e-10
    coarse, _ = installed(mech, run.bed, grid, ops, rate_basis="per-site", transport_substeps=1)
    assert jnp.isinf(coarse(*args)[2])


def test_registered_inverse(experiment, monkeypatch):
    """Compare a registered equilibrium fit with independent scaled elimination."""
    from circx.mkm.reactors import tcat_fit
    from examples.tcat.run import fit

    monkeypatch.setattr(axial_fit, "AXIAL_SOLVERS", axial_fit.AXIAL_SOLVERS.copy())
    monkeypatch.setattr(axial_fit, "prepare", axial_fit.prepare)
    tcat_fit.register()
    original = bridge.prepare

    def prepare(mech, config, run, dt, *, scaled, **kwargs):
        if scaled:
            return original(mech, config, run, dt, scaled=True, **kwargs)
        name = tcat_fit.solver_name("equilibrium", config["velocity"])
        ready = axial_fit.prepare(mech, config, run, dt, solver=name)
        assert ready.integrate.contract["transport"] == "smooth_upwind2"
        return ready

    monkeypatch.setattr(bridge, "prepare", prepare)
    fit(experiment, limited=True, smooth="smooth_upwind2")


def test_installed_inventory_plugins(experiment):
    import json

    from tcat_kinetics import mechanism

    from examples.tcat.run import DEFAULT_SPEC

    plugins = pytest.importorskip("tcat_fit.solver_plugins", reason="requires tcat-fit 0.4.0")
    qe, run = experiment
    finite = mechanism.from_document(json.loads(DEFAULT_SPEC.read_bytes()))
    config = dict(mechanism.spec_reactor(qe), convection="upwind2")
    registry = axial_fit.AXIAL_SOLVERS.copy()
    original = axial_fit.prepare
    for name, mech, wrong, chemistry in (
        ("circx-finite-adaptive", finite, qe, "finite"),
        ("circx-finite-guarded", finite, qe, "finite"),
        ("circx-finite-weno5z", finite, qe, "finite"),
        ("circx-finite-oweno3", finite, qe, "finite"),
        ("circx-finite-smooth-koren", finite, qe, "finite"),
        ("circx-finite-muscl-outlet", finite, qe, "finite"),
        ("circx-finite-inventory", finite, qe, "finite"),
        ("circx-equilibrium-startup", qe, finite, "equilibrium"),
    ):
        live = "plugin:" + name
        pin = plugins.canonical(live)
        assert pin.startswith(live + "@")
        with pytest.raises(ValueError, match="pinned"):
            plugins.canonical(pin + "0")
        with pytest.raises(ValueError, match="QE"):
            axial_fit.prepare(wrong, config, run, .004, solver=pin)
        p = axial_fit.prepare(mech, config, run, .004, solver=pin)
        assert p.solver == pin and p.integrate.contract["chemistry"] == chemistry
        if mech is finite:
            transport = name.removeprefix("circx-finite-").replace("-", "_")
            expected = transport if transport in ("guarded", "adaptive") else "standard"
            if transport in ("muscl_outlet", "weno5z", "oweno3", "smooth_koren"):
                assert p.integrate.contract["transport"] == transport
                assert p.grid.convection == "upwind2"
            assert p.integrate.contract["rate_precision"] == expected
        if mech is qe:
            assert p.integrate.contract["startup_refinement"] == (24, 8)
        k = jnp.ones(mech.n_slots)
        y, worst = p.outlet.with_certificate(k, p.inlet[:28], p.theta0, p.c0)
        assert y.shape == (28, len(mech.gas))
        assert worst <= 1.e-10 and jnp.all(jnp.isfinite(y) & (y >= 0))
    assert registry == axial_fit.AXIAL_SOLVERS and original is axial_fit.prepare
