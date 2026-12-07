"""Time the complete 16-step CIRCX forward solve with JAX JIT disabled."""
import argparse
import json
import os
from pathlib import Path
import sys

from run import peak_rss_mib, pin_logical_cpu
import time

def main(output):
    # Match the CPU affinity set by the compiled CIRCX and DiscOpt driver.
    cpu_id = pin_logical_cpu()
    import jax
    import numpy as np
    from circx_arm import make_runner
    from reference import design

    if not jax.config.jax_disable_jit or not jax.config.jax_enable_x64:
        raise RuntimeError("Set JAX_DISABLE_JIT=1 and JAX_ENABLE_X64=1 before starting Python.")
    case = json.loads(Path(__file__).with_name("case.json").read_text())
    steps = 16
    times = np.linspace(0., case["end_time"], steps + 1)
    z = (np.arange(case["cells"]) + 0.5) * case["length"] / case["cells"]
    obs = design(case, steps)
    with np.load(output / "circx-16.npz") as saved:
        target, compiled = saved["target"], saved["history"]
    with np.load(output / "discopt-16.npz") as saved:
        full_space = saved["history"]
    runner = make_runner(case, times, z, obs, target, case["sigma"])
    theta = np.log(case["rates"])
    timings = []
    for _ in range(2):
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        state = runner(theta)["history"]
        timings.append({"wall_s": time.perf_counter() - wall_start, "cpu_s": time.process_time() - cpu_start})
        np.testing.assert_allclose(state, compiled, atol=1e-8, rtol=1e-7)
        np.testing.assert_allclose(state, full_space, atol=1e-8, rtol=1e-7)
    diagnostics = runner.diagnose(theta)
    if not diagnostics["success"]:
        raise ArithmeticError(diagnostics)
    record = {"steps": steps, "cells": case["cells"], "first_call": timings[0],
              "second_call": timings[1], "jax_disable_jit": bool(jax.config.jax_disable_jit),
              "logical_cpu": cpu_id, "native_threads": os.getenv("OMP_NUM_THREADS"),
              "max_full_trajectory_difference": float(np.max(np.abs(state - full_space))),
              "peak_rss_mib": peak_rss_mib()}
    if sys.platform.startswith("linux"):
        record["peak_rss_mib_linux"] = record["peak_rss_mib"]
    (output / "no-jit.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
