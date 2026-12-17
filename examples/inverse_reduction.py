"""Fit a transient A ⇌ B → I → P with kinetic and calibration uncertainty."""

import jax
import jax.numpy as jnp
import numpy as np
import circx as cx

jax.config.update("jax_enable_x64", True)
M = np.array([[-1.0, 0.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]])


def build(grid, species, reactions):
    _, n = grid
    times = jnp.linspace(0.0, 2.0, n + 1)

    def rates(t, y, q):
        a, b, i, _ = y
        forward = jnp.array([2000 * a, jnp.exp(q[0]) * b, 4000 * i])
        return forward, jnp.array([3000 * b, 0.0, 0.0])

    part = cx.chemical_dae(
        M,
        rates,
        jnp.zeros(4),
        pssh_species=species,
        equilibrium_reactions=reactions,
        transport=lambda t, y, q: jnp.array([1.0, 0.0, 0.0, 0.0]),
        admissible=lambda t, y, q: jnp.all(y >= -1e-12),
    )
    method = cx.BackwardEuler(root_atol=1e-12, root_rtol=1e-12, constraint_atol=1e-10)

    def evaluate(q):
        run = cx.simulate(part.problem, q, grid=times, method=method)
        y = part.species_states(run.states)
        # Feed minus gas inventory recovers net exchange, even in QE.
        a, b, i, p = y[:: n // 8].T
        xi = jnp.column_stack((times[:: n // 8] - a, p + (0 if 2 in species else i), p))
        signal = jnp.column_stack((a * jnp.exp(q[1]), p))
        return cx.PartitionPrediction(
            signal[1:7], 0.02**2 * jnp.eye(2), xi, signal[7:], run.success
        )

    return evaluate


def run(*, screen=True):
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
    y = np.zeros(4)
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
    return cx.fit_partitions(
        build,
        data,
        np.log([1.3, 1.0]),
        jnp.exp,
        grids=[(1, 256), (1, 512)],
        screen=screen,
        limits=limits,
        profiles=[0],
        offsets=[[-0.1, 0.0], [0.1, 0.0]],
        pssh_species=[2, 1],
        equilibrium_reactions=[0],
    )


if __name__ == "__main__":
    result = run()
    print("Finite fit", result.reference[-1].targets)
    for t in result.trials:
        print(t.added, t.failures or "accepted", t.changes)
