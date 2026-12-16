"""Run both reproducible mixed-species transport suites on the installed API."""

from functools import partial
import itertools
import jax
import numpy as np
from circx.core.integration.adaptive_transport import adaptive_transport

jax.config.update("jax_enable_x64", True)


def sweep(rng, scheme, dtype, n, ns, periodic, variable):
    rows = 64

    def cast(x):
        return np.asarray(x, dtype=dtype)

    w = cast(10 ** rng.uniform(-0.8, 0.8, (rows, ns)))
    c = cast(np.tile([0.85, 0.6, 0.4, 0.2, 0.12, 0.08, 0.05, 0.01], 8))
    y = rng.dirichlet(np.ones(ns), size=(rows, n))
    y *= rng.uniform(size=(rows, n, 1))
    y[:, 1] = rng.dirichlet(np.ones(ns), size=rows)
    y[::2, n // 2 :] = 0
    y = cast(y * (1 - c[:, None, None]) / w[:, None, :])
    inlet = None if periodic else cast(rng.dirichlet(np.ones(ns), size=rows) * 0.13 / w)
    co = cast(10 ** rng.uniform(-2, 0.3, rows))
    fo = cast(10 ** rng.uniform(-4, 0.2, (rows, ns)))
    fo[::4] = 0
    co[1::4] = 0
    feed = cast(rng.uniform(0.2, 1, rows)) if variable else None
    volume = np.ones(n)
    if not periodic:
        volume[-1] = 0.5
    run = jax.jit(
        jax.vmap(
            partial(adaptive_transport, scheme=scheme),
            in_axes=(0, None if periodic else 0, 0, 0, 0, 0 if variable else None),
        )
    )
    result = run(y, inlet, co, fo, w, feed)
    z, flux = map(np.asarray, (result.state, result.boundary_transfer))
    assert np.all(result.success), (
        scheme,
        dtype,
        n,
        ns,
        periodic,
        variable,
        np.flatnonzero(~result.success),
    )
    assert (z >= 0).all() and ((z * w[:, None, :]).sum(-1) < 1).all()
    diff = np.einsum("n,bni->bi", volume, z.astype(float) - y) - flux
    defect = np.max(abs(diff * w)) / volume.sum()
    assert defect < (1e-5 if dtype == np.float32 else 1e-12)
    return defect


for method in ["upwind2", "muscl", "smooth_muscl", "smooth_upwind2"]:
    for seed, sizes in [
        (751, [(4, 1), (11, 3), (27, 7), (51, 12)]),
        (93529, [(6, 12), (17, 1), (38, 4), (60, 2)]),
    ]:
        rng = np.random.default_rng(seed)
        for dtype in [np.float64, np.float32]:
            results = [
                sweep(rng, method, dtype, n, ns, periodic, variable)
                for (n, ns), periodic, variable in itertools.product(
                    sizes, [False, True], [False, True]
                )
            ]
            print(
                method,
                seed,
                dtype.__name__,
                len(results) * 64,
                "passed, worst balance",
                max(results),
            )
