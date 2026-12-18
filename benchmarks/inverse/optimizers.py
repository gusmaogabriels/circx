"""Reproduce the same kinetic refits in a fresh CPU process per optimizer."""

import argparse
import json
import os
import subprocess
import sys
from time import perf_counter

import numpy as np


def measure(method):
    import jax
    import circx as cx
    from examples.inverse_reduction import inputs

    kw = inputs()
    data = kw.pop("data")
    initial = kw.pop("initial")
    start = perf_counter()
    results = cx.fit_partitions(
        **kw,
        optimizer=method,
        batch=True,
        data=np.stack([data, data * [1.003, 1.0], data]),
        initial=np.stack([initial, np.log([1.27, 1.01]), initial]),
        maxiter=100,
        score_tol=1e-7,
    )
    jax.effects_barrier()
    elapsed = perf_counter() - start
    records = []
    for result in results:
        if result.pssh_species != (2,) or result.equilibrium_reactions != (0,):
            raise AssertionError("unexpected reduction")
        fits = result.reference + tuple(f for t in result.trials for f in t.fits)
        fields = ("parameters", "loss", "targets", "observed", "expected", "anchors", "penalties")
        records.append(
            dict(
                decisions=[(t.added, t.failures, t.refit_attempted) for t in result.trials],
                values=np.concatenate(
                    [np.ravel(getattr(f, k)) for f in fits for k in fields]
                ).tolist(),
            )
        )
    if records[0] != records[2] or records[0] == records[1]:
        raise AssertionError("unexpected reuse across datasets")
    return dict(method=method, seconds=elapsed, records=records)


if __name__ == "__main__":
    methods = ["scipy", "newton", "hybrid"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=methods)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("supply positive repeats")
    if args.method:
        print(json.dumps(measure(args.method), allow_nan=False))
    else:
        control = None
        for i in range(args.repeats):
            for method in methods:
                output = subprocess.check_output(
                    [sys.executable, __file__, "--method", method],
                    env=dict(os.environ, JAX_ENABLE_COMPILATION_CACHE="false", JAX_PLATFORMS="cpu"),
                    text=True,
                )
                report = json.loads(output)
                records = report.pop("records")
                if control is None:
                    control = records
                for model, baseline in zip(records, control, strict=True):
                    if model["decisions"] != baseline["decisions"]:
                        raise AssertionError("different selection decisions")
                    np.testing.assert_allclose(
                        model["values"], baseline["values"], rtol=2e-6, atol=1e-7
                    )
                print(json.dumps(dict(report, repeat=i)), flush=True)
            methods = methods[1:] + methods[:1]
