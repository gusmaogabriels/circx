"""Common kinetic constraints over transport-coupled cells."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx

jax.config.update("jax_enable_x64", True)


def test_transport_and_equilibrium_keep_slow_inventory_and_derivatives():
    # A <-> B and B -> B+I, I -> sink. Only A exchanges between two cells.
    # At QE A=B, so storage of A+B halves the local exchange rate in A.
    def rates(t, y, q):
        a, b, i = y.T
        return jnp.stack([50 * a, b, 100 * i], 1), jnp.stack([50 * b, 0 * b, 0 * b], 1)

    def flow(t, y, q):
        return jnp.zeros_like(y).at[:, 0].set(q[0] * (y[::-1, 0] - y[:, 0]))

    def observe(grid, t, y, q, s, r):
        assert (s, r) == ((2,), (0,))
        return cx.PartitionPrediction(
            y.reshape(len(t), -1), jnp.eye(6), y[:, :, 1] - y[0, :, 1], y[-1:].reshape(1, -1), True
        )

    model = cx.SpatialDiscovery(
        [[-1, 0, 0], [1, 0, 0], [0, 1, -1]],
        rates,
        lambda g: np.array([[2.0, 2.0, 0.02], [1.0, 1.0, 0.01]]),
        lambda g: np.linspace(0, 1, g[1] + 1),
        cx.BackwardEuler(),
        observe,
        1.0,
        0.1,
        10.0,
        transport=flow,
        admissible=lambda t, y, q: jnp.all(y >= 0),
    )
    grid = (2, 8)
    predict = model(grid, (2,), (0,))
    q = jnp.array([0.5])
    pred = jax.jit(predict)(q)
    assert pred.success
    a, b, i = np.array(pred.readings).reshape(9, 2, 3).transpose(2, 0, 1)
    np.testing.assert_allclose((a + b).sum(1), 6.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    np.testing.assert_allclose(i * 100, b, atol=1e-12, rtol=0)
    expected = 1.5 + 0.5 * (1 + 0.5 / 8) ** (-np.arange(9, dtype=float))
    np.testing.assert_allclose(a[:, 0], expected, atol=1e-12, rtol=0)

    def last(p):
        return predict(p).readings[-1, 0]

    for diff in (jax.jacfwd, jax.jacrev):
        gradient = jax.jit(diff(last))(q)
        np.testing.assert_allclose(gradient, -0.5 * (1 + 0.5 / 8) ** -9, atol=1e-11, rtol=0)

    times, trajectory, _ = model._kernels(grid)
    success, (_, _, decay, _, _) = trajectory(q, times)
    assert success
    np.testing.assert_allclose(decay[0, :, 0], 50.5)
    np.testing.assert_allclose(decay[0, :, 3], 100.0)
    with pytest.raises(ValueError, match="initial"):
        model((1, 8), (), ())
    with pytest.raises(ValueError, match="local"):
        model(grid, (3,), ())


def test_shared_pssh_requires_interior_and_outlet():
    # Uniform I=1/100 with unit production. At steady inventory the product
    # forms at unit rate in every cell on either mesh.
    def rates(t, y, q):
        flux = jnp.stack((jnp.ones(len(y)), 100 * y[:, 0]), axis=1)
        return flux, jnp.zeros_like(flux)

    def observe(grid, t, y, q, s, r):
        signal = y[:: grid[1] // 2, -1, 1:] * q[0]
        return cx.PartitionPrediction(
            signal[1:2], jnp.eye(1), t[:: grid[1] // 2], signal[-1:], True
        )

    model = cx.SpatialDiscovery(
        [[1, -1], [0, 1]],
        rates,
        lambda g: np.tile([0.01, 0.0], (g[0], 1)),
        lambda g: np.linspace(0.0, 1.0, g[1] + 1),
        cx.BackwardEuler(),
        observe,
        1.0,
        0.1,
        10.0,
        admissible=lambda t, y, q: jnp.all(y >= 0),
    )

    def fit(m):
        return cx.fit_partitions(
            m,
            [[0.75]],
            [1.0],
            lambda q: q,
            compiled=True,
            profiles=[0],
            grids=[(1, 4), (2, 2), (2, 4)],
            limits=cx.ReductionLimits(0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1),
        )

    accepted = fit(model)
    assert accepted.pssh_species == (0,) and not accepted.equilibrium_reactions
    assert accepted.trials[-1].rechecked[0].relaxation_count == pytest.approx(100.0)
    np.testing.assert_allclose(accepted.trials[-1].fits[-1].targets, [1.5], atol=1e-10, rtol=0)
    # Same outlet, but an empty first interior cell on the fine spatial grid.
    bad = replace(
        model, initial=lambda g: np.column_stack((np.r_[np.zeros(g[0] - 1), 0.01], np.zeros(g[0])))
    )
    rejected = fit(bad)
    assert not rejected.pssh_species and "startup imbalance" in rejected.nominations[0].failures
    assert rejected.nominations[0].peak == 1.0


def test_shared_qe_and_exchange_at_fixed_ratio():
    # Each local exchange mode decays at 14 per second. A single storage
    # row decays at most at 8 per second, below the screening threshold.
    def observe(grid, t, y, q, s, r):
        signal = y[:: grid[1] // 2, :, 1].mean(axis=1, keepdims=True) * q[0]
        return cx.PartitionPrediction(
            signal[1:2],
            jnp.eye(1),
            y[:: grid[1] // 2, :, 1].mean(1) - y[0, :, 1].mean(),
            signal[-1:],
            True,
        )

    model = cx.SpatialDiscovery(
        [[-1.0], [1.0]],
        lambda t, y, q: (7 * y[:, :1], 7 * y[:, 1:]),
        lambda g: np.ones((g[0], 2)),
        lambda g: np.linspace(0, 1, g[1] + 1),
        cx.BackwardEuler(),
        observe,
        1.0,
        0.1,
        10.0,
        transport=lambda t, y, q: y[::-1] - y,
    )
    fit = cx.fit_partitions(
        model,
        [[1.5]],
        [1.0],
        lambda q: q,
        compiled=True,
        profiles=[0],
        grids=[(1, 4), (2, 2), (2, 4)],
        limits=cx.ReductionLimits(0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 1.0, 0.1),
    )
    assert not fit.pssh_species and fit.equilibrium_reactions == (0,)
    assert fit.nominations[-1].relaxation_count == pytest.approx(14.0)
    # A non-equilibrium start reveals any missed cell in the speed probe.
    transient = replace(model, initial=lambda g: np.tile([2.0, 0.0], (g[0], 1)))
    _, _, probe = transient._kernels((2, 4), batched=True)
    ok, read, _ = probe(np.ones(1), np.array([[1.0, 1.0, 2.0], [1.0, 1.0, 10.0]]))
    assert np.all(ok)
    np.testing.assert_allclose(
        read[:, 0, 0], 1 - (1 + 14 * np.array([2.0, 10.0]) / 4) ** -2, atol=1e-12, rtol=0
    )
