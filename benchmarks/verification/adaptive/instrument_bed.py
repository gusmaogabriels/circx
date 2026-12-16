"""Evaluate synthetic measurement schedules after compare_bed.py."""

import argparse
from ast import literal_eval
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
import circx as cx


def check(folder, output, extra=None):
    times = np.arange(200) * 0.004
    # Each entry gives the signal, sampling period, exposure and illustrative SD.
    # Use the same trigger for every grid. No gas line or detector delay.
    schedules = {
        "outlet O2 point": ("O2 ppm", 0.020, 0, 50.0),
        "outlet O2 mean": ("O2 ppm", 0.020, 0.008, 50.0),
        "surface at 1 mm": ("CO2* at 1 mm", 0.080, 0.040, 0.001),
        "surface at 0.125 mm": ("CO2* at 0.125 mm", 0.080, 0.040, 0.001),
    }
    budget = 0.25
    weights = {}
    for name, (_, period, width, _) in schedules.items():
        starts = np.arange(0, 0.796 - width, period)
        W = cx.exposure_weights(times, starts, width)
        np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            np.einsum("ij,j->i", W, times), starts + width / 2, atol=1e-14, rtol=0
        )
        weights[name] = W

    @lru_cache(None)
    def readings(scheme, plan, case):
        tag = "-".join(map(str, (scheme, *plan, case)))
        path = folder / f"{tag}.npz"
        if not path.exists() and extra is not None:
            path = extra / path.name
        with np.load(path) as f:
            gas, th = f["gas"], f["th"]
            assert f["res"] <= 1e-10
        cells = plan[0] - 1
        assert cells % 10 == 0 and th.shape == (200, cells + 1, 4)
        assert gas.shape == (200, cells, 3) and gas.min() >= 0
        assert (2 * gas[..., 0] + gas[..., 1] + gas[..., 2]).max() <= 0.5
        assert th.min() >= 0 and th.sum(axis=-1).max() <= 1
        signals = {"O2 ppm": gas[:, -1, 1] * 1e6, "CO2* at 1 mm": th[:, cells // 10, 3]}
        if cells % 80 == 0:
            signals["CO2* at 0.125 mm"] = th[:, cells // 80, 3]
        data = {
            name: np.einsum("ij,j->i", weights[name], signals[key])
            for name, (key, *_) in schedules.items()
            if key in signals
        }

        # These windows have endpoints on the saved 4 ms grid. Independently
        # check the exposure averages by summing the enclosed trapezoids.
        for name, y in data.items():
            key, period, width, _ = schedules[name]
            step, size = round(period / 0.004), round(width / 0.004)
            x = signals[key]
            ref = (
                x[::step]
                if not size
                else [
                    np.mean((x[j : j + size] + x[j + 1 : j + size + 1]) / 2)
                    for j in range(0, len(x) - size, step)
                ]
            )
            np.testing.assert_allclose(y, ref, rtol=1e-12, atol=1e-9 if key == "O2 ppm" else 1e-14)
        return data

    rows = []
    with (folder.parent / "comparisons.csv").open() as src:
        pairs = list(csv.DictReader(src))
    if extra is not None:
        for axis, a, b in [
            ("deep time", (321, 256, 4), (321, 512, 2)),
            ("deep transport", (321, 16, 64), (321, 16, 160)),
            ("deep mesh", (321, 16, 160), (641, 16, 160)),
            ("transport check", (321, 16, 160), (321, 16, 640)),
            ("transport check", (641, 16, 160), (641, 16, 640)),
            ("fixed mesh", (321, 16, 640), (641, 16, 640)),
            ("fixed mesh", (641, 16, 640), (1281, 16, 640)),
        ]:
            pairs.append(
                dict(
                    scheme="upwind2", case="moderate-empty", axis=axis, base=str(a), refined=str(b)
                )
            )
    for pair in pairs:
        scheme, case = pair["scheme"], pair["case"]
        a = readings(scheme, literal_eval(pair["base"]), case)
        other = "muscl" if pair["axis"] == "vs MUSCL" else scheme
        b = readings(other, literal_eval(pair["refined"]), case)
        for name, values in a.items():
            _, period, width, sd = schedules[name]
            report = cx.measurement_change(values, b[name], sigma=sd)
            raw = np.linalg.norm(values - b[name])
            np.testing.assert_allclose(report.distance * sd, raw, rtol=1e-12, atol=1e-15)
            rows.append(
                dict(
                    scheme=scheme,
                    axis=pair["axis"],
                    case=case,
                    base=pair["base"],
                    refined=pair["refined"],
                    measurement=name,
                    count=len(values),
                    period_s=period,
                    width_s=width,
                    assumed_sd=sd,
                    max_change=report.marginal_max * sd,
                    worst_start_s=report.worst_reading * period,
                    joint=report.distance,
                    budget=budget,
                    within_budget=report.distance <= budget,
                    change_norm=raw,
                )
            )
    print(readings.cache_info().misses, "runs,", len(pairs), "pairs,", len(rows), "comparisons")
    if extra is not None:
        refine_sequences(readings, schedules, budget)
    with output.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for axis in ("cross mesh", "time 321"):
        for scheme in ("upwind2", "muscl"):
            for name in schedules:
                worst = max(
                    (
                        r
                        for r in rows
                        if (r["axis"], r["scheme"], r["measurement"]) == (axis, scheme, name)
                    ),
                    key=lambda r: r["joint"],
                )
                print(axis, scheme, name, worst["case"], worst["joint"], worst["max_change"])


def refine_sequences(readings, schedules, budget):
    # Reuse the forward solves. The pilot only sees one level at a time.
    def spatial(grid):
        return readings("upwind2", (len(grid), 16, 640), "moderate-empty")

    def temporal(grid):
        r = len(grid) - 1
        return readings("upwind2", (321, r, 1024 // r), "moderate-empty")

    for label, solve, initial, count in [("space", spatial, 320, 2), ("time", temporal, 16, 5)]:
        for name, (_, _, _, sd) in schedules.items():
            plan = cx.refine_measurements(
                solve,
                lambda sol, idx: sol[name],
                grid=np.linspace(0, 1, initial + 1),
                sigma=sd,
                budget=budget,
                consecutive=2,
                max_refinements=count,
            )
            print(label, name, plan.reason, len(plan.grid) - 1, "ratios", plan.changes[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extra", type=Path, help="additional single-case runs")
    args = parser.parse_args()
    check(args.folder, args.output, args.extra)
