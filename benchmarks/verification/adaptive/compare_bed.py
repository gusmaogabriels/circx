"""Compare bed results at the same 200 times and downstream positions."""

import csv
import argparse
from pathlib import Path
import numpy as np


def pairs(scheme):
    for name, plans in [
        ("mesh", [(n, 4, 64) for n in (11, 21, 41, 81, 161)]),
        ("fine mesh", [(n, 8, 128) for n in (81, 161, 321)]),
        ("time", [(81, r, 128 // r) for r in (1, 2, 4, 8, 16)]),
        ("transport", [(81, 4, s) for s in (32, 64, 128)]),
        ("cross mesh", [(161, 16, 64), (321, 16, 64)]),
        ("time 161", [(161, 8, 128), (161, 16, 64)]),
        ("time 321", [(321, 8, 128), (321, 16, 64)]),
        ("fast time", [(81, r, 128 // r) for r in (16, 32, 64, 128)]),
    ]:
        for a, b in zip(plans, plans[1:]):
            yield name, a, b

    if scheme == "upwind2":
        for n in (81, 161, 321):
            yield "vs MUSCL", (n, 8, 128), (n, 8, 128)
        for n in (161, 321):
            for r in (16, 32, 64, 128):
                yield f"local {n}", (n, r, 1024 // r), (n, 2 * r, 512 // r)
        for r in (32, 64, 128, 256):
            yield "local mesh", (161, r, 1024 // r), (321, r, 1024 // r)


def compare(folder, scheme, case, a, b):
    def load(plan, method):
        tag = "-".join(map(str, (method, *plan, case)))
        with np.load(folder / f"{tag}.npz") as f:
            y, th = f["gas"], f["th"]
            assert y.shape == (200, plan[0] - 1, 3) and th.shape == (200, plan[0], 4)
            assert np.isfinite(y).all() and np.isfinite(th).all()
            assert f["res"] <= 1e-10 and y.min() >= 0 and th.min() >= 0
            assert (y @ np.array([2.0, 1.0, 1.0])).max() < 1 and th.sum(axis=-1).max() <= 1
        return y, th[:, 1:]

    stride, remainder = divmod(b[0] - 1, a[0] - 1)
    assert not remainder and stride >= 1
    yg, ys = (
        abs(x - y[:, stride - 1 :: stride])
        for x, y in zip(load(a, scheme), load(b, "muscl" if a == b else scheme))
    )
    out = yg[:, -1] * 1e6
    i, j, k = np.unravel_index(ys.argmax(), ys.shape)
    return dict(
        case=case,
        CO=out[:, 0].max(),
        O2=out[:, 1].max(),
        CO2=out[:, 2].max(),
        outlet_ppm=out.max(),
        field_ppm=yg.max() * 1e6,
        coverage=ys.max(),
        coverage_time_ms=i * 4,
        coverage_position_mm=(j + 1) * 10 / (a[0] - 1),
        coverage_slot=k,
    )


def report(folder, partial):
    records = []
    for scheme in ("muscl", "upwind2"):
        for axis, a, b in pairs(scheme):
            try:
                cases = ["moderate-empty", "moderate-prefill"]
                if axis.startswith("local"):
                    cases = ["moderate-empty"]
                elif axis != "fast time":
                    cases += ["unit-empty", "unit-prefill"]
                comparisons = [compare(folder, scheme, c, a, b) for c in cases]
            except FileNotFoundError:
                if partial:
                    continue
                raise
            worst = max(comparisons, key=lambda d: d["coverage"])
            print(
                f"{scheme:7} {axis:10} {str(a):15} {str(b):15}",
                *(
                    f"{max(c[k] for c in comparisons):10.5g}"
                    for k in ("CO", "O2", "CO2", "field_ppm", "coverage")
                ),
                worst["case"],
                worst["coverage_slot"],
                worst["coverage_time_ms"],
            )
            records.extend(
                dict(scheme=scheme, axis=axis, base=a, refined=b, **c) for c in comparisons
            )
    if not partial:
        for method in ("upwind2", "muscl"):
            for axis in ("mesh", "fine mesh", "time", "transport"):
                cohort = [c for c in records if c["scheme"] == method and c["axis"] == axis]
                maxima = [
                    max(c["outlet_ppm"] for c in cohort if c["base"] == a)
                    for label, a, b in pairs(method)
                    if label == axis
                ]
                if not np.all(np.diff(maxima) < 0):
                    raise ArithmeticError((method, axis, maxima))
        with (folder.parent / "comparisons.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    print(
        "Scheme  axis       (N,r,s) base    refined         CO ppm     O2 ppm    CO2 ppm   field ppm  coverage   worst coverage case, slot, ms"
    )
    report(args.folder, args.partial)
