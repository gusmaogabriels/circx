"""Independent finite-rate and reduced solutions for simultaneous QE and QSS."""

import jax
import jax.numpy as jnp
import numpy as np
import circx as cx


def exact(t, k, reduced):
    # A receives unit feed, A <-> B has equal coefficients k.
    # C receives 0.01 k + t and converts to D with coefficient k.
    split = 0 if reduced else -np.expm1(-2 * k * t) / (4 * k)
    lag = 0 if reduced else -np.expm1(-k * t) / (k * k)
    a = 1 + t / 2
    c = 0.01 + t / k - lag
    d = 0.01 * k * t + t * t / 2
    if not reduced:
        d = d + 0.01 - c
    return np.column_stack((a + split, a - split, c, d))


def check():
    matrix = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    initial = jnp.array([1.0, 1.0, 0.01, 0.0])

    def rates(t, y, k):
        return k * jnp.array([y[0], y[2]]), k * jnp.array([y[1], 0.0])

    def feed(t, y, k):
        return jnp.array([1.0, 0.0, 0.01 * k + t, 0.0])

    full = cx.chemical_dae(matrix, rates, initial, transport=feed)
    for k in (100.0, 1000.0):
        previous = None
        for n in (512, 1024, 2048):
            t = np.arange(n + 1) / n
            selected = cx.select_partition(
                matrix,
                rates,
                initial,
                k,
                grid=t,
                horizon=1.0,
                transport=feed,
                atol=0.002,
                candidates=[((2,), (0,))],
                screen=dict(
                    state_scales=np.ones(4),
                    max_accumulation_rate=0.1,
                    min_chemical_throughput=0.01,
                    min_exchange_rate=0.01,
                    balance_fraction=0.01,
                    min_decay_times=10.0,
                ),
            )
            gap = np.abs(exact(t, k, True) - exact(t, k, False)).max()
            accepted = selected.selected is not None
            assert accepted == (gap <= 0.002)
            errors = []
            for part, reduced in ((full, False), (selected.partition, accepted)):
                result = cx.simulate(part.problem, k, grid=t)
                assert result.success
                y = np.asarray(part.species_states(result.states))
                np.testing.assert_allclose(y[:, 0] + y[:, 1], 2 + t, atol=1.0e-10, rtol=0)
                errors.append(abs(y - exact(t, k, reduced)).max())
            if accepted:
                # Instrument senses D alone. Check the same reduction with
                # two hypothetical precisions, holding exposures fixed.
                windows = cx.exposure_weights(t, np.arange(10) / 10, 0.05)

                def record(states):
                    return np.einsum("ij,j->i", windows, states[:, 3])

                ref = cx.simulate(full.problem, k, grid=t)
                assert ref.success
                finite = record(np.asarray(full.species_states(ref.states)))
                reduced_data = record(y)
                # Exact difference in D is the extra C inventory.
                decay = -np.expm1(-k * 0.05) / (k * 0.05)
                starts = np.arange(10) / 10
                delta = (starts + 0.025) / k - (1 - np.exp(-k * starts) * decay) / k**2
                np.testing.assert_allclose(reduced_data - finite, delta, atol=2e-6, rtol=0)
                for sd in (0.01, 0.001):
                    score = cx.measurement_change(finite, reduced_data, sigma=sd)
                    assert (score.distance <= 0.25) == (sd == 0.01)
                    print("reduction", n, "SD", sd, "joint distance", score.distance)
            print(
                k, n, selected.trials[0].reason, "analytic gap", gap, "errors", errors, flush=True
            )
            assert max(errors) < 1 / n
            if previous is not None:
                assert max(errors) < 0.6 * previous
            previous = max(errors)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    check()
