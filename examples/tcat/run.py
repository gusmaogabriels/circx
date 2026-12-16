import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .bed_example import bridge

DEFAULT_SPEC = Path(__file__).resolve().parent / "inputs" / "model-spec-co-ox-axial-tst.json"


def experiment():
    from tcat_fit import axial_fit
    from tcat_kinetics import axial, mechanism
    from tcat_reduce.network import equilibrate

    jax.config.update("jax_enable_x64", True)
    raw = DEFAULT_SPEC.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "306b800fd7344c26ebda1315ea128470ddc493cd9b7561188817d5361d880349"
    ):
        raise ValueError("unexpected model specification, see sources.txt")
    doc = json.loads(raw)
    child = equilibrate(doc, 3).document
    child["reactor"]["nodes"] = 11
    mech = mechanism.from_document(child)
    bed = axial.Bed(
        length_m=0.010,
        diameter_m=0.0039,
        void_fraction=0.85,
        particle_diameter_m=90e-6,
        catalyst_mass_kg=5e-6,
        site_density_mol_per_kg=0.0117,
    )
    q = 110e-6 / 60
    t = np.arange(0, 1, 0.01)
    run = axial_fit.AxialRun(
        label="synthetic",
        temperature_K=433.15,
        bed=bed,
        channels={"Ar": (t, np.where(t > 0.5, 0.005, 0.001))},
        censored={},
        conditions={
            "pressure_Pa": 107400.0,
            "carrier_m3_s": 0.9 * q,
            "injector_m3_s": 0.1 * q,
            "total_flow_m3_s": q,
            "injector_mol_frac": {"CO": 0.45, "Ar": 0.04},
            "carrier": "He",
            "carrier_mol_frac": {"O2": 0.2},
            "feed_mol_frac": {"O2": 0.18, "Ar": 0.001},
        },
    )
    return mech, run


def switch_operators(experiment, stencil):
    from tcat_kinetics import axial

    mech, run = experiment
    grid = axial.AxialGrid(n_nodes=11, convection=stencil, outlet="psu")
    ops = axial.build_operators(
        mech,
        run.bed,
        grid,
        temperature_K=run.temperature_K,
        pressure_Pa=107400.0,
        feed_mol_frac={"CO": 0.045, "O2": 0.18, "CO2": 0.0},
        total_flow_m3_s=110e-6 / 60,
        dt=0.004,
        carrier="He",
        tracer="Ar",
        injector_fraction=0.5,
        injector_species="CO",
    )
    return grid, ops


def diagnostics(case):
    """Compare stencils on the same synthetic oxygen front, without changing the fit."""
    from tcat_fit.joint import default_start
    from tcat_kinetics import thermo_model

    from .bed_example.diagnostics import co2_response, transport_numbers

    mech, run = case
    grid, ops = switch_operators(case, "upwind1")
    groups = transport_numbers(run.bed, grid, ops)
    rho = groups["inventory_ratio"]
    print("Synthetic O2 front, 4 ms reaction and two 2 ms transport steps")
    print(f"Half-step Courant {groups['courant_half']:.6g}, site/gas inventory {rho:.6g}")
    for name, fo, pe in zip(ops["species"], groups["fourier_half"], groups["peclet_cell"]):
        print(f"{name:4} half-step Fourier {fo:.6g}, cell Peclet {pe:.6g}")
    for stencil in ("upwind1", "centred", "upwind2"):
        _, trial = switch_operators(case, stencil)
        # Initially empty interior. Only the boundary vector contributes.
        oxygen = 0.18 * np.asarray(trial["q_half"])[mech.gas.index("O2")]
        minimum = float(oxygen.min())
        status = "reject before reaction" if minimum < 0 else "nonnegative oxygen"
        print(f"{stencil:8} first half-step min O2 {minimum:.6g}, {status}")

    model = thermo_model.build_from_spec(mech, [run])
    k = 10.0 ** np.asarray(
        model.log10_constants(default_start(model), run.temperature_K, model.gas_terms[0])
    )
    load, explicit = co2_response(k, ops["dt"], rho, coupled=False)
    _, finite = co2_response(k, ops["dt"], rho, coupled=True)
    print(f"Local CO2 probe at 18% O2, prescribed-gas load {load:.6g}")
    print(f"CO2 output slope, prescribed gas {explicit:.6g}, coupled inventory {finite:.6g}")
    if explicit < 0:
        print("A prescribed-gas update would overdraw CO2. The interior uses coupled inventory.")


def check_forward(experiment, velocity, *, limited=False, smooth=False):
    from tcat_fit import axial_fit
    from tcat_fit.joint import default_start
    from tcat_kinetics import mechanism, thermo_model

    mech, run = experiment
    model = thermo_model.build_from_spec(mech, [run])
    k = 10 ** jnp.asarray(model.log10_constants(default_start(model), 433.15, model.gas_terms[0]))
    reactor = dict(
        mechanism.spec_reactor(mech),
        velocity=velocity,
        convection="upwind2" if limited else "upwind1",
    )
    for chemistry in ("coox-inventory", "coox-scaled"):
        ready = bridge.prepare(
            mech, reactor, run, 0.004, scaled=chemistry == "coox-scaled", limited=limited, smooth=smooth
        )
        assert ready.integrate.contract["chemistry"] == chemistry
        assert axial_fit.certificate_at(ready, k) <= 1e-10
        args = (k, ready.inlet, ready.theta0, ready.c0)
        gas, theta, worst = ready.integrate(*args)
        assert worst <= 1e-10
        total = ready.operators["concentration_total"]
        if chemistry == "coox-inventory":
            reference = gas / total, theta
            continue
        np.testing.assert_allclose(gas / total, reference[0], atol=1e-11, rtol=0)
        np.testing.assert_allclose(theta, reference[1], atol=1e-11, rtol=0)
        out = ready.outlet.all(*args)
        np.testing.assert_allclose(out, gas[:, -1] / total, atol=1e-12, rtol=0)
        np.testing.assert_allclose(ready.outlet(*args, "CO2"), out[:, 2], atol=1e-12)
        concentrations, cert = ready.outlet.with_certificate(*args)
        assert cert <= 1e-10
        np.testing.assert_allclose(concentrations, gas[:, -1], atol=1e-11, rtol=0)
        print(
            velocity,
            "maximum absolute difference in gas fractions and coverages",
            float(jnp.max(jnp.abs(gas / total - reference[0]))),
            float(jnp.max(jnp.abs(theta - reference[1]))),
            "certificate",
            float(cert),
        )


def fit(experiment, *, limited=False, smooth=False):
    """Exercise actual joint optimization, including TCAT's derivative audit."""
    from tcat_fit import axial_fit
    from tcat_fit.joint import default_start
    from tcat_kinetics import mechanism, thermo_model

    mech, run = experiment
    model = thermo_model.build_from_spec(mech, [run])
    config = dict(
        mechanism.spec_reactor(mech),
        velocity="psu-variable",
        convection="upwind2" if limited else "upwind1",
    )
    prepared = bridge.prepare(mech, config, run, 0.004, scaled=False, limited=limited, smooth=smooth)
    start = default_start(model)
    free = model.names.index("dHact_k1")
    truth = start.copy()
    truth[free] += 2.0  # kJ/mol
    k = 10.0 ** model.log10_constants(jnp.asarray(truth), run.temperature_K, model.gas_terms[0])
    traces = np.asarray(prepared.outlet.all(k, prepared.inlet, prepared.theta0, prepared.c0))
    assert np.isfinite(traces).all()

    # Interpolate onto the observation clock. Use a reproducible, small
    # nonzero residual so that the derivative audit has a meaningful scale.
    channels = run.channels.copy()
    times = channels["Ar"][0][1:]
    rng = np.random.default_rng(71)
    for name in ("CO", "CO2"):
        values = np.interp(times, prepared.times, traces[:, mech.gas.index(name)])
        channels[name] = times, values + rng.normal(size=len(times)) * np.ptp(values) * 0.0003
    observed = replace(prepared, run=replace(run, channels=channels))
    pins = {
        name: start[i] for i, name in enumerate(model.names) if i not in (free, model.slices()[-1])
    }
    result = axial_fit.fit_joint_axial(
        model, [observed], start, n_multistart=1, max_nfev=12, pins=pins
    )
    assert result.converged and result.jacobian_was_finite
    assert result.derivative_audit["verdict"] == "verified"
    assert not result.derivative_audit["unusable_columns"]
    assert result.newton_residual_max <= 1e-10
    np.testing.assert_allclose(result.theta[free], truth[free], atol=0.01, rtol=0)
    # Fit exactly the same noisy observations with the registered scaled solver.
    alt = bridge.prepare(
        mech,
        config,
        observed.run,
        0.004,
        scaled=True,
        limited=limited, smooth=smooth,
    )
    scaled = axial_fit.fit_joint_axial(model, [alt], start, n_multistart=1, max_nfev=12, pins=pins)
    assert scaled.converged and scaled.jacobian_was_finite
    assert scaled.derivative_audit["verdict"] == "verified"
    assert not scaled.derivative_audit["unusable_columns"]
    assert scaled.newton_residual_max <= 1e-10
    np.testing.assert_allclose(scaled.theta, result.theta, atol=1e-7, rtol=0)
    np.testing.assert_allclose(scaled.rss, result.rss, rtol=1e-7, atol=1e-12)
    print(
        "target",
        truth[free],
        "kJ/mol, derivative audits",
        result.derivative_audit["verdict"],
        scaled.derivative_audit["verdict"],
    )
    print(
        "TCAT fit, dimensional and scaled",
        result.theta[free],
        scaled.theta[free],
        "rss",
        result.rss,
        scaled.rss,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a synthetic CO oxidation switch locally.")
    parser.add_argument("--fit", action="store_true", help="also recover one activation enthalpy")
    parser.add_argument(
        "--diagnostics", action="store_true", help="report transport and inventory checks"
    )
    parser.add_argument(
        "--limited", action="store_true", help="use conservative limited second-order transport"
    )
    parser.add_argument(
        "--smooth", action="store_true", help="use fixed-schedule smooth MUSCL transport"
    )
    parser.add_argument(
        "--smooth-upwind2", action="store_true", help="use fixed-schedule smooth limited upwind2"
    )
    args = parser.parse_args()
    if args.smooth_upwind2:
        if args.smooth:
            parser.error("choose one smooth reconstruction")
        args.smooth = "smooth_upwind2"
    if args.smooth:
        args.limited = True
    if not __debug__:
        parser.error("use Python without -O")
    print("solver source digest", bridge.SOURCE, "JAX", jax.__version__)
    case = experiment()
    if args.diagnostics:
        diagnostics(case)
    check_forward(case, "psu-variable", limited=args.limited, smooth=args.smooth)
    check_forward(case, "frozen", limited=args.limited, smooth=args.smooth)
    if args.fit:
        fit(case, limited=args.limited, smooth=args.smooth)
