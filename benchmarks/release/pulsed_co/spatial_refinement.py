"""Spatial refinement of the pulsed bed, with time error checked on each mesh."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags, kron

from reference import Bed


MESHES = (4, 8, 16, 32, 64)
CIRCX_MESHES = (4, 8, 16)
COMMON_INTERVALS = 128


def load_case(cells):
    data = json.loads(Path(__file__).with_name("case.json").read_text())
    return {**data, "cells": cells}


def timeline(case, intervals=COMMON_INTERVALS):
    return np.linspace(0.0, case["end_time"], intervals + 1)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def physical(history):
    return (np.isfinite(history).all() and history.min() >= -1e-8
            and history[:, :, 3:].sum(axis=-1).max() <= 1 + 1e-8)


def reference_step(case, output):
    bed = Bed(case)
    cells = case["cells"]
    grid = timeline(case)
    rates = np.asarray(case["rates"])
    adjacency = diags([np.ones(cells-1), np.ones(cells), np.ones(cells-1)], [-1, 0, 1])
    pattern = kron(adjacency, np.ones((7, 7)), format="csc")
    histories = {}
    for method in ("BDF", "Radau"):
        result = solve_ivp(bed.rhs, (grid[0], grid[-1]), bed.initial, method=method,
                           t_eval=grid, args=(rates,), rtol=1e-10, atol=2e-13,
                           jac_sparsity=pattern, max_step=0.075)
        if not result.success or not np.array_equal(result.t, grid):
            raise ArithmeticError(f"{method}, {cells} cells: {result.message}")
        history = result.y.T.reshape(len(grid), cells, 7)
        if not physical(history):
            raise ArithmeticError(f"Inadmissible {method} trajectory on {cells} cells")
        histories[method] = history
    difference = float(np.abs(histories["BDF"] - histories["Radau"]).max())
    if difference >= 5e-7:
        raise ArithmeticError(f"Time references differ by {difference:g} on {cells} cells")
    np.save(output / f"reference-{cells}.npy", histories["Radau"])
    return difference


def circx_step(case, output, steps):
    import jax
    from circx_arm import make_runner

    jax.config.update("jax_enable_x64", True)
    cells = case["cells"]
    grid = timeline(case, steps)
    centers = (np.arange(cells) + 0.5) * case["length"] / cells
    sample = np.array([[steps, cells-1, 2]])
    run = make_runner(case, grid, centers, sample, np.zeros(1), case["sigma"])
    result = run(np.log(case["rates"]), audit=True)
    history = result["history"][::steps // COMMON_INTERVALS]
    if not physical(history) or len(history) != COMMON_INTERVALS + 1:
        raise ArithmeticError(f"Inadmissible or incomplete CIRCX trajectory on {cells} cells")
    np.save(output / f"circx-{cells}-{steps}.npy", history)


def differences(coarse, finer):
    # Each bin in the coarse field equals two equally sized fine control volumes.
    restricted = finer.reshape(coarse.shape[0], coarse.shape[1], 2, 7).mean(axis=2)
    return {
        "gas_field_rms": rms(coarse[:, :, :3] - restricted[:, :, :3]),
        "coverage_field_rms": rms(coarse[:, :, 3:] - restricted[:, :, 3:]),
        "outlet_CO2_rms": rms(coarse[:, -1, 2] - finer[:, -1, 2]),
    }


def report(output, time_controls):
    records = {"software": {k: importlib.metadata.version(k) for k in ("circx", "jax", "scipy")},
               "common_output_times": COMMON_INTERVALS + 1,
               "BDF_Radau_max_abs": time_controls, "spatial_RMS_differences": {},
               "observed_orders": {}, "circx_time_refinement": {},
               "circx_spatial_differences": {}, "checks": {}}
    checks = records["checks"]
    for cells in CIRCX_MESHES:
        ref = np.load(output / f"reference-{cells}.npy")
        rows = {}
        for steps in (512, 1024):
            h = np.load(output / f"circx-{cells}-{steps}.npy")
            rows[steps] = {
                "outlet_CO2_relative_L2": rms(h[:, -1, 2] - ref[:, -1, 2]) / rms(ref[:, -1, 2]),
                "coverage_RMS": rms(h[:, :, 3:] - ref[:, :, 3:]),
                "gas_RMS": rms(h[:, :, :3] - ref[:, :, :3]),
            }
        records["circx_time_refinement"][cells] = rows
        for field in rows[512]:
            checks[f"time_{cells}_{field}"] = rows[1024][field] < rows[512][field]
        checks[f"outlet_relative_accuracy_{cells}"] = rows[1024]["outlet_CO2_relative_L2"] < 0.02
    pairs = []
    for cells in MESHES[:-1]:
        coarse = np.load(output / f"reference-{cells}.npy")
        fine = np.load(output / f"reference-{2*cells}.npy")
        diff = differences(coarse, fine)
        records["spatial_RMS_differences"][cells] = diff
        pairs.append(diff)
        if 2*cells in CIRCX_MESHES:
            ch = np.load(output / f"circx-{cells}-1024.npy")
            fh = np.load(output / f"circx-{2*cells}-1024.npy")
            paired = differences(ch, fh)
            records["circx_spatial_differences"][cells] = paired
            # Bound the contribution of time integration to the measured mesh difference.
            for field in diff:
                checks[f"time_contamination_{cells}_{field}"] = abs(paired[field] - diff[field]) < 0.10 * diff[field]
    for field in pairs[0]:
        ratios = [np.log2(a[field] / b[field]) for a, b in zip(pairs, pairs[1:])]
        records["observed_orders"][field] = ratios
        checks[f"decreasing_on_refinement_{field}"] = all(x > 0 for x in ratios)
    records["passed"] = all(checks.values())
    (output / "spatial-refinement.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    if not records["passed"]:
        raise ArithmeticError(f"Failed checks: {[k for k, v in checks.items() if not v]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--circx-cells", type=int, choices=CIRCX_MESHES)
    parser.add_argument("--steps", type=int, choices=(512, 1024))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.circx_cells:
        if not args.steps:
            parser.error("--steps is required for a CIRCX run")
        circx_step(load_case(args.circx_cells), args.output, args.steps)
        return
    time_controls = {n: reference_step(load_case(n), args.output) for n in MESHES}
    # Each static mesh creates a different JAX executable. Release it after each run.
    for n in CIRCX_MESHES:
        for steps in (512, 1024):
            subprocess.run([sys.executable, __file__, "--output", str(args.output),
                            "--circx-cells", str(n), "--steps", str(steps)], check=True)
    report(args.output, time_controls)


if __name__ == "__main__":
    main()
