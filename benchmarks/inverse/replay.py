"""Pair the same proposed partitions with and without early rejection.

Run from the root with PYTHONPATH=. and the matching wheel installed.
Each process includes JAX compilation in its first timed call. Repeats in
a process rebuild model functions, and may compile again.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def measure(screen, repeats):
    from examples.inverse_reduction import run

    for repeat in range(repeats):
        start = perf_counter()
        result = run(screen=screen)
        elapsed = perf_counter() - start
        decisions = [(t.added, not t.failures) for t in result.trials]
        print(
            json.dumps(
                dict(
                    screen=screen,
                    repeat=repeat,
                    seconds=elapsed,
                    decisions=decisions,
                    refits=sum(t.refit_attempted for t in result.trials),
                    reference=result.reference[-1].targets.tolist(),
                    accepted=[t.fits[-1].targets.tolist() for t in result.trials if not t.failures],
                )
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--mode", choices=["all", "screen"])
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeats required")
    if args.mode:
        measure(args.mode == "screen", args.repeats)
    else:
        import numpy as np

        reference = None
        for mode in ("screen", "all", "all", "screen"):
            output = subprocess.check_output(
                [
                    sys.executable,
                    str(Path(__file__)),
                    "--mode",
                    mode,
                    "--repeats",
                    str(args.repeats),
                ],
                text=True,
            )
            for line in output.splitlines():
                row = json.loads(line)
                if reference is None:
                    reference = row
                if row["decisions"] != reference["decisions"]:
                    raise AssertionError("partition decisions changed")
                for key in ("reference", "accepted"):
                    np.testing.assert_allclose(row[key], reference[key], rtol=1e-9, atol=1e-11)
                print(line, flush=True)
