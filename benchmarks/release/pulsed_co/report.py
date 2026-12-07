"""Verify the matched CO oxidation trajectories, time-step refinement and curvature."""
import argparse
import json
from pathlib import Path

import numpy as np


LEVELS = (16, 32, 64, 128)
ARMS = ("circx", "discopt")
GAS = ("CO", "O2", "CO2")
COVERAGES = ("CO*", "O2*", "O*", "CO2*")


def integrate(values, times):
    return float(np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(times)))


def read_run(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def max_abs(value):
    return float(np.max(np.abs(value)))


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def time_indices(dense, requested):
    indices = np.searchsorted(dense, requested)
    indices = np.clip(indices, 0, dense.size - 1)
    previous = np.maximum(indices - 1, 0)
    indices = np.where(np.abs(dense[previous] - requested) < np.abs(dense[indices] - requested),
                       previous, indices)
    np.testing.assert_allclose(dense[indices], requested, rtol=0, atol=1e-10)
    return indices


def physical(history):
    if history.ndim != 3 or history.shape[2] != 7 or not np.isfinite(history).all():
        raise ValueError(f"Invalid (time, cell, species) trajectory, shape {history.shape}")
    theta = history[:, :, 3:]
    vacancy = 1.0 - theta.sum(axis=-1)
    limits = dict(min_gas=float(history[:, :, :3].min()), min_coverage=float(theta.min()),
                  max_coverage=float(theta.max()), min_vacancy=float(vacancy.min()),
                  max_vacancy=float(vacancy.max()))
    limits["admissible"] = min(limits["min_gas"], limits["min_coverage"],
                               limits["min_vacancy"]) >= -1e-8
    return limits


def error_summary(state, ref):
    err = state - ref
    return {
        "gas_relative_l2": relative(state[:, :, :3], ref[:, :, :3]),
        "surface_relative_l2": relative(state[:, :, 3:], ref[:, :, 3:]),
        "outlet_CO2_relative_l2": relative(state[:, -1, 2], ref[:, -1, 2]),
        "max_abs_by_field": dict(zip(GAS + COVERAGES,
                                     np.abs(err).max(axis=(0, 1)).tolist(), strict=True)),
    }


def peak(values, times):
    j = int(np.argmax(values))
    return {"value": float(values[j]), "time": float(times[j])}


def pulse_metrics(state, times, rates):
    # S4 forms adsorbed CO2. S5 exchanges it with the gas. During a pulse the
    # two fluxes differ as CO2* accumulates or depletes at each axial cell.
    co_star, _, o_star, co2_star = np.moveaxis(state[:, :, 3:], -1, 0)
    vacancy = 1.0 - state[:, :, 3:].sum(axis=2)
    oxidation = rates[6]*co_star*o_star - rates[7]*co2_star*vacancy
    exchange = rates[8]*co2_star - rates[9]*state[:, :, 2]*vacancy
    co2 = state[:, -1, 2]
    return {"outlet_CO2_peak": peak(co2, times),
            "outlet_CO2_time_integral": integrate(co2, times),
            "net_surface_oxidation_per_site_time_integral": integrate(oxidation.mean(axis=1), times),
            "net_CO2_desorption_per_site_time_integral": integrate(exchange.mean(axis=1), times)}


def pulse_error(value, ref):
    return {"outlet_CO2_peak_value_error": value["outlet_CO2_peak"]["value"] - ref["outlet_CO2_peak"]["value"],
            "outlet_CO2_peak_time_error": value["outlet_CO2_peak"]["time"] - ref["outlet_CO2_peak"]["time"],
            **{name + "_error": value[name] - reference for name, reference in ref.items()
               if isinstance(reference, float)}}


def balances(state, times, case):
    # Independent whole-bed C/O balance. All internal finite-volume fluxes cancel.
    gas_atoms = np.array([[1, 1], [0, 2], [1, 2]])
    adsorbate_atoms = np.array([[1, 1], [0, 2], [0, 1], [1, 2]])
    dz = case["length"] / state.shape[1]
    capacity = case["site_capacity"] / case["porosity"]
    velocity = case["superficial_velocity"] / case["porosity"]
    inventory = dz * (state[:, :, :3] @ gas_atoms + capacity * (state[:, :, 3:] @ adsorbate_atoms)).sum(axis=1)
    end_times = times[1:]
    phase = (end_times - 0.75) / 1.5
    inlet_co = np.where((phase > 0) & (phase < 1), 0.55 * np.sin(np.pi*phase)**2, 0.0)
    inlet = np.stack([inlet_co, np.full_like(inlet_co, 0.18), np.zeros_like(inlet_co)], axis=1)
    outward = velocity * ((state[1:, -1, :3] - inlet) @ gas_atoms)
    residual = np.diff(inventory, axis=0) + np.diff(times)[:, None] * outward
    return {"carbon_max_abs_step_defect": max_abs(residual[:, 0]),
            "oxygen_max_abs_step_defect": max_abs(residual[:, 1])}


def timings(row):
    result = {}
    for name in ("forward_wall_s", "forward_cpu_s", "hessian_wall_s", "hessian_cpu_s", "peak_rss_mib"):
        if name in row:
            values = np.asarray(row[name], dtype=float)
            if not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError(f"Invalid timing/resource {name}: {values}")
            result[name] = float(np.median(values))
    if not {"forward_wall_s", "forward_cpu_s", "peak_rss_mib"} <= result.keys():
        raise ValueError("Missing a forward timing or process memory measurement")
    return result


def curvature(first, second):
    comparisons = {}
    passed = True
    for key in ("gradient", "gn", "hessian"):
        a, b = first[key], second[key]
        shape = (10,) if key == "gradient" else (10, 10)
        if a.shape != shape or b.shape != shape or not all(np.isfinite(x).all() for x in (a,b)):
            raise ValueError(f"Expected finite ten-log-rate {key} arrays")
        agrees = bool(np.allclose(a, b, rtol=2e-6, atol=1e-7))
        entry = {"relative_l2": relative(a, b), "max_abs": max_abs(a-b), "agrees": agrees}
        passed &= agrees
        if key != "gradient":
            for arm, matrix in zip(ARMS, (a, b), strict=True):
                symmetry = relative(matrix, matrix.T)
                eig = np.linalg.eigvalsh(0.5*(matrix+matrix.T))
                entry[arm] = {"relative_asymmetry": symmetry, "eigenvalues": eig.tolist()}
                passed &= symmetry < 1e-8
                if key == "gn":
                    passed &= float(eig[0]) >= -1e-10*max(1.0, float(eig[-1]))
        comparisons[key] = entry
    comparisons["observed_vs_fisher_relative_l2"] = {
        arm: relative(data["hessian"], data["gn"]) for arm, data in zip(ARMS, (first, second), strict=True)}
    comparisons["passed"] = bool(passed)
    return comparisons


def compare(output, case):
    rates = np.asarray(case["rates"], dtype=float)
    ref = read_run(output / "reference.npz")
    dense = ref["times"]
    truth = ref["history"]
    if dense.ndim != 1 or not np.all(np.diff(dense)>0) or len(dense) != len(truth):
        raise ValueError("Reference time grid and trajectory are inconsistent")
    common = np.linspace(dense[0], dense[-1], LEVELS[0] + 1)
    common_truth = truth[time_indices(dense, common)]
    ref_pulse = pulse_metrics(truth, dense, rates)
    result = {"reference_physical": physical(truth), "reference_pulse": ref_pulse,
              "fixed_space_cells": int(truth.shape[1]), "shared_error_grid_intervals": LEVELS[0],
              "levels": {}, "checks": {}}
    checks = result["checks"]
    checks["reference_admissible"] = result["reference_physical"]["admissible"]
    resources = {arm: json.loads((output / (arm + ".json")).read_text()) for arm in ARMS}
    previous = {}
    for steps in LEVELS:
        runs = {arm: read_run(output / f"{arm}-{steps}.npz") for arm in ARMS}
        level = {}
        for arm, data in runs.items():
            times, state = data["times"], data["history"]
            np.testing.assert_allclose(times, np.linspace(dense[0], dense[-1], steps+1), rtol=0, atol=1e-10)
            native_ref = truth[time_indices(dense, times)]
            if state.shape != native_ref.shape:
                raise ValueError(f"Trajectory dimensions differ for {arm} at {steps} intervals")
            common_err = error_summary(state[time_indices(times, common)], common_truth)
            subset_ref = pulse_metrics(native_ref, times, rates)
            monitor = pulse_metrics(state, times, rates)
            metrics = {"physical": physical(state), "error_at_native_times": error_summary(state, native_ref),
                       "error_at_common_times": common_err, "pulse": monitor,
                       "pulse_error_vs_dense_reference": pulse_error(monitor, ref_pulse),
                       "pulse_error_vs_reference_at_same_times": pulse_error(monitor, subset_ref),
                       "resources": timings(resources[arm][str(steps)])}
            metrics["whole_bed_atom_balance"] = balances(state, times, case)
            checks[f"{arm}_{steps}_whole_bed_atom_balance"] = max(metrics["whole_bed_atom_balance"].values()) < 1e-8
            # The likelihood always observes the same three gases at the outlet
            # at the 16 strictly positive times on the common clock.
            predicted = state[time_indices(times, common[1:]), -1, :3].ravel()
            expected = common_truth[1:, -1, :3].ravel()
            reconstructed_loss = float(0.5 * np.square((predicted - expected)/case["sigma"]).sum())
            checks[f"{arm}_{steps}_observations_and_loss"] = bool(
                np.allclose(data["predicted"], predicted, rtol=1e-8, atol=1e-10) and
                np.isclose(data["loss"], reconstructed_loss, rtol=1e-8, atol=1e-10))
            metrics["loss_at_generating_rates"] = reconstructed_loss
            if arm in previous:
                metrics["observed_order_on_common_grid"] = {
                    key: float(np.log2(previous[arm][key]/common_err[key]))
                    for key in ("gas_relative_l2","surface_relative_l2","outlet_CO2_relative_l2")
                    if min(previous[arm][key], common_err[key]) > 0}
            previous[arm] = common_err
            checks[f"{arm}_{steps}_admissible"] = metrics["physical"]["admissible"]
            checks[f"{arm}_{steps}_initial_state"] = bool(np.allclose(state[0], truth[0], rtol=0, atol=1e-8))
            level[arm] = metrics
        a, b = runs["circx"]["history"], runs["discopt"]["history"]
        level["pair"] = {"max_abs_full_trajectory": max_abs(a-b), "relative_l2_full_trajectory": relative(a,b)}
        checks[f"pair_{steps}_full_trajectory"] = bool(np.allclose(a,b,rtol=1e-7,atol=1e-8))
        level["discopt_to_circx_ratio"] = {
            key: level["discopt"]["resources"][key]/level["circx"]["resources"][key]
            for key in level["circx"]["resources"] if key in level["discopt"]["resources"]}
        if steps == 32:
            level["curvature"] = curvature(runs["circx"], runs["discopt"])
            checks["curvature_at_32"] = level["curvature"]["passed"]
        result["levels"][str(steps)] = level
    for arm in ARMS:
        for key in ("gas_relative_l2", "surface_relative_l2", "outlet_CO2_relative_l2"):
            start = result["levels"][str(LEVELS[0])][arm]["error_at_common_times"][key]
            end = result["levels"][str(LEVELS[-1])][arm]["error_at_common_times"][key]
            checks[f"{arm}_refinement_{key}"] = end < start
        finest = result["levels"][str(LEVELS[-1])][arm]["error_at_common_times"]
        checks[f"{arm}_finest_outlet_CO2_error"] = finest["outlet_CO2_relative_l2"] < 0.05
        checks[f"{arm}_finest_surface_error"] = finest["surface_relative_l2"] < 0.0075
    result["passed"] = all(checks.values())
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=root/"results")
    parser.add_argument("--case", type=Path, default=root/"case.json")
    args = parser.parse_args()
    case = json.loads(args.case.read_text())
    report = compare(args.results, case)
    (args.results/"comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["passed"]:
        raise SystemExit("Failed checks: " + ", ".join(k for k,v in report["checks"].items() if not v))
    print("Verified time-step refinement, full gas/surface trajectories and both curvature matrices.")
