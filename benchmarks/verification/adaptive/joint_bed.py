"""Solve or replay synthetic TCAT histories on paired space-time rectangles."""

from functools import lru_cache
from pathlib import Path
import argparse

import numpy as np
import circx as cx


def run(folder, fine=False, generate=False):
    grid, limits, subdivisions = (
        ((320, 16), (640, 32), 2560) if fine else ((160, 8), (320, 256), 1024)
    )
    times = 0.004 * np.arange(200)
    gas = cx.exposure_weights(times, np.arange(40) * 0.02, 0.008)
    surface = cx.exposure_weights(times, np.arange(10) * 0.08, 0.04)

    @lru_cache(None)
    def solve(cells, refine):
        path = folder / f"upwind2-{cells + 1}-{refine}-{subdivisions // refine}-moderate-empty.npz"
        if generate and not path.exists():
            from benchmarks.verification.adaptive.bed_refinement import study

            study(
                folder,
                ["upwind2"],
                ["moderate-empty"],
                [(cells + 1, refine, subdivisions // refine)],
            )
        with np.load(path) as f:
            y, th = f["gas"], f["th"]
            if not (
                f["res"] <= 1e-10
                and y.min() >= 0
                and th.min() >= 0
                and (2 * y[..., 0] + y[..., 1] + y[..., 2]).max() <= 0.5
                and th.sum(-1).max() <= 1
            ):
                return None
            assert (
                cells % 80 == 0 and y.shape == (200, cells, 3) and th.shape == (200, cells + 1, 4)
            )
            return np.einsum("ij,j->i", gas, y[:, -1, 1]) * 1e6, np.einsum(
                "ij,j->i", surface, th[:, cells // 80, 3]
            )

    for name, observe, sd in [
        ("outlet O2", lambda y: y[0], 50.0),
        ("surface CO2*", lambda y: y[1], 0.001),
        ("both", lambda y: np.concatenate(y), np.repeat([50.0, 0.001], [40, 10])),
    ]:
        result = cx.resolve_experiment(
            solve, observe, grid=grid, limits=limits, sigma=sd, budget=0.25, consecutive=1
        )
        print(name, result.reason)
        for row in result.checks:
            print(row.grid, row.axis, f"{row.reading:.5g}", row.passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fine", action="store_true")
    parser.add_argument(
        "--generate",
        action="store_true",
        help="solve missing histories on demand with the TCAT example dependencies",
    )
    run(**vars(parser.parse_args()))
