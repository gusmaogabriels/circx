"""Independent mesh, coupled time and transport studies on the synthetic TCAT bed.

Use PYTHONPATH=src:. with the TCAT example dependencies. Supply a private
output folder for the numeric cache. Each run recalculates the trajectories.
"""

import argparse
from dataclasses import replace
from pathlib import Path
import time
import numpy as np
import jax
from tcat_kinetics import axial
from examples.tcat.run import experiment, switch_operators
from examples.tcat.bed_example.tcat_declared import compile_axial_integrator, first_failure


def study(folder, schemes, cases, plans, *, on_solution=None):
    if on_solution is None:
        folder.mkdir(exist_ok=True, parents=True)
    mech, run = experiment()
    base, _ = switch_operators((mech, run), "upwind2")
    rejected = []
    for scheme in schemes:
        for n, refine, sub in plans:
            grid = replace(base, n_nodes=n)
            ops = axial.build_operators(
                mech,
                run.bed,
                grid,
                temperature_K=run.temperature_K,
                pressure_Pa=107400.0,
                feed_mol_frac={"CO": 0.045, "O2": 0.18, "CO2": 0.0},
                total_flow_m3_s=110e-6 / 60,
                dt=0.004 / refine,
                carrier="He",
                tracer="Ar",
                injector_fraction=0.5,
                injector_species="CO",
            )
            assert tuple(ops["species"]) == ("CO", "O2", "CO2")
            total = ops["concentration_total"]
            inlet = np.zeros((199 * refine + 1, 3))
            inlet[:, 1] = 0.18
            inlet[:, 0] = 0.045 * np.clip(np.arange(len(inlet)) / refine - 99.0, 0.0, 1.0)
            solve, _ = compile_axial_integrator(
                mech,
                run.bed,
                grid,
                ops,
                velocity="psu-variable",
                rate_basis="per-site",
                limited=True,
                adaptive_scheme=scheme,
                max_fraction=1.0 / sub,
                transport_budget=max(256, 2 * sub),
            )
            dz = grid.spacing(run.bed.length_m)
            # A lower bound on donor slack of 0.5 ensures a fixed substep here.
            co = ops["dt"] * 0.5 * ops["superficial_velocity"] / (run.bed.void_fraction * dz)
            fo = ops["dt"] * 0.5 * max(ops["dispersion"]) / dz**2
            assert 2 * (co * ops["inert_feed_fraction"] / 0.5**2 + fo) / sub <= 0.80
            for name in cases:
                tag = f"{scheme}-{n}-{refine}-{sub}-{name}"
                k = (
                    np.ones(9)
                    if name.startswith("unit")
                    else 10.0 ** np.array([1.1, -4.7, 1.1, -4.7, 5.8, 5.7, -18.1, 5.7, 11.5])
                )
                c = np.zeros((n - 1, 3))
                if name.endswith("prefill"):
                    c[:] = inlet[0]

                def run_bed(rates):
                    gas, th, res, d = solve.with_diagnostics(
                        rates, inlet * total, np.zeros((n, 4)), c * total
                    )
                    gas, th = np.asarray(gas) / total, np.asarray(th)
                    ok = bool(d["trajectory_valid"]) and float(res) <= 1e-10
                    if not ok:
                        raise ArithmeticError((tag, first_failure(d), float(res)))
                    slack = 1.0 - (2.0 * gas[..., 0] + gas[..., 1] + gas[..., 2])
                    assert np.all(d["endpoint_domain"]) and gas.min() >= 0 and slack.min() >= 0.5
                    assert th.min() >= 0 and th.sum(axis=-1).max() <= 1.0
                    return gas, th, float(res), slack

                if on_solution is not None:
                    # Consume synchronously while these operators are active.
                    on_solution(n, mech.constant_names, k, run_bed)
                    continue
                tic = time.monotonic()
                try:
                    gas, th, res, slack = run_bed(k)
                except ArithmeticError as exc:
                    rejected.append(tag)
                    print("REJECT", exc, flush=True)
                    continue
                np.savez(folder / f"{tag}.npz", gas=gas[::refine], th=th[::refine], res=float(res))
                print(
                    tag,
                    f"{time.monotonic() - tic:.2f}s",
                    f"min slack={slack.min():.5g}",
                    f"res={float(res):.4g}",
                    flush=True,
                )
            jax.clear_caches()
    if rejected:
        raise ArithmeticError(f"Rejected trajectories: {rejected}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--schemes", nargs="+", choices=["muscl", "upwind2"], default=["muscl", "upwind2"]
    )
    p.add_argument(
        "--cases",
        nargs="+",
        choices=["unit-empty", "unit-prefill", "moderate-empty", "moderate-prefill"],
        default=["unit-empty", "unit-prefill", "moderate-empty", "moderate-prefill"],
    )
    p.add_argument("--plans", nargs="+", help="nodes,refinement,substeps")
    args = p.parse_args()
    plans = (
        [(n, 4, 64) for n in (11, 21, 41, 81, 161)]
        + [(81, r, 128 // r) for r in (1, 2, 4, 8, 16)]
        + [(81, 4, 128)]
    )
    if args.plans:
        plans = [tuple(map(int, a.split(","))) for a in args.plans]
    study(args.folder, args.schemes, args.cases, plans)
