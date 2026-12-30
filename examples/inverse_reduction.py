"""Fit a transient A ⇌ B → I → P with kinetic and calibration uncertainty."""

import jax
import jax.numpy as jnp
import numpy as np
import circx as cx

jax.config.update("jax_enable_x64", True)
M = np.array([[-1.0, 0.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]])


def initial(prefill):
    return np.array([0.6, 0.4, 0.4 * 1.4 / 4000, 0.0]) if prefill else np.zeros(4)


def experiment(prefill=False, *, routes=False):
    y0 = initial(prefill)

    def coefficients(t, q):
        # Prepared at k=1.4. Ramp to the fitted frequency in the first 250 ms.
        k = jnp.exp(q[0])
        if prefill:
            k = 1.4 + (k - 1.4) * jnp.minimum(t / 0.25, 1.0)
        return jnp.array([2000., k, 4000.]), jnp.array([3000., 0., 0.])

    def rates(t, y, q):
        f, r = coefficients(t, q)
        return f * y[:-1], r * y[1:]

    def observe(grid, times, y, q, species, reactions):
        _, n = grid
        # Feed minus gas inventory recovers net exchange, even in QE.
        a, b, i, p = y[:: n // 8].T
        xi = jnp.column_stack(
            (times[:: n // 8] + y0[0] - a, p + (0 if 2 in species else i - y0[2]), p)
        )
        signal = jnp.column_stack((a * jnp.exp(q[1]), p))
        return cx.PartitionPrediction(signal[1:7], 0.02**2 * jnp.eye(2), xi, signal[7:], True)

    return cx.KineticDiscovery(
        M,
        cx.RouteMassAction(M, coefficients) if routes else rates,
        y0,
        lambda grid: jnp.linspace(0.0, 2.0, grid[1] + 1),
        cx.BackwardEuler(root_atol=1e-12, root_rtol=1e-12, constraint_atol=1e-10),
        observe,
        horizon=0.25,
        balance_fraction=0.10,
        min_relaxations=10.0,
        transport=lambda t, y, q: jnp.array([1.0, 0.0, 0.0, 0.0]),
        admissible=lambda t, y, q: jnp.all(y >= -1e-12),
    )


def build(grid, species, reactions):
    return experiment()(grid, species, reactions)


def inputs(*, screen=True, automatic=False, prefill=False, routes=False):
    # Independent dense backward Euler solve on a fixed 256-step grid.
    operator = np.array(
        [
            [-2000.0, 3000.0, 0.0, 0.0],
            [2000.0, -3001.4, 0.0, 0.0],
            [0.0, 1.4, -4000.0, 0.0],
            [0.0, 0.0, 4000.0, 0.0],
        ]
    )
    h = 2.0 / 256
    y = initial(prefill)
    data = []
    for i in range(1, 193):
        y = np.linalg.solve(np.eye(4) - h * operator, y + [h, 0.0, 0.0, 0.0])
        if i % 32 == 0:
            data.append([1.02 * y[0], y[3]])
    limits = cx.ReductionLimits(
        sensitivity=0.05,
        readings=0.25,
        extent=0.005,
        target=0.25,
        covariance=0.1,
        likelihood=1.0,
        profile=0.5,
        validation=0.25,
    )
    model = experiment(prefill, routes=routes)
    return dict(
        build=model if automatic else model.__call__,
        data=np.array(data),
        initial=np.log([1.3, 1.0]),
        targets=jnp.exp,
        grids=[(1, 256), (1, 512)],
        screen=screen,
        limits=limits,
        profiles=[0],
        offsets=[[-0.1, 0.0], [0.1, 0.0]],
        pssh_species=() if automatic else [2, 1],
        equilibrium_reactions=() if automatic else [0],
    )


def run(*, screen=True, automatic=False, prefill=False, routes=False):
    return cx.fit_partitions(**inputs(screen=screen, automatic=automatic, prefill=prefill, routes=routes))


if __name__ == "__main__":
    for prepared in (False, True):
        print("Prepared" if prepared else "Empty")
        result = run(automatic=True, prefill=prepared)
        for record in result.nominations:
            print(record)
        print("Finite fit", result.reference[-1].targets)
        for t in result.trials:
            print(t.added, t.failures or "accepted", t.changes)
