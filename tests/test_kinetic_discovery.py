"""Regression cases tied to Discovery.lean and the physical fit example."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx
from circx.mkm.inverse.discovery import _metrics
from circx.mkm.inverse.reduction import _Model, _relative
from examples.inverse_reduction import experiment, run

jax.config.update("jax_enable_x64", True)


def test_integral_hides_startup_and_inactivity():
    d = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    g = np.array([[1.0, 0.0, 1.0], [100.0, 0.0, 1.0]])
    peak, area, _, active, balanced = _metrics(np.array([0.0, 2.0]), d, g, g, 0.1)
    assert peak[0] == 1 and area[0] == pytest.approx(1 / 101)
    assert not active[1] and area[2] == 1
    assert balanced.tolist() == [False, True, False]


def test_startup_and_joint_refit():
    empty = run(automatic=True)
    assert len(empty.nominations) == 7 and not empty.trials
    vacancy = empty.nominations[2]
    assert vacancy.failures == ("startup imbalance",)
    assert vacancy.peak < 0.04
    assert vacancy.startup_peak == pytest.approx(1 / (1 + 2 * 4000 * 1e-5))
    assert "one-way" in empty.nominations[5].failures
    assert "startup imbalance" in empty.nominations[4].failures

    prepared = run(automatic=True, prefill=True)
    assert prepared.nominations[1].speed_validation > 6
    assert "speed readings" in prepared.nominations[1].failures
    assert prepared.pssh_species == (2,) and prepared.equilibrium_reactions == (0,)
    assert [t.added for t in prepared.trials] == [("PSSH", 2), ("QE", 0)]
    last = prepared.trials[-1]
    assert len(last.rechecked) == 2 and all(not x.failures for x in last.rechecked)
    assert last.fits[-1].anchors.shape == (1, 4)
    np.testing.assert_allclose(last.fits[-1].targets, [1.4, 1.02], rtol=0.005)

    # At the true frequency, PSSH storage drops out. Exact QE fixes B at
    # 40% of the A+B inventory. Verify both algebraic rows and slow balance.
    model = experiment(True)
    part = model._partition((2,), (0,))
    t = model.times((1, 512))
    sol = cx.simulate(part.problem, np.log([1.4, 1.02]), grid=t, method=model.method)
    assert sol.success
    a, b, i, p = np.asarray(part.species_states(sol.states)).T
    np.testing.assert_allclose(2000 * a, 3000 * b, atol=1e-9, rtol=0)
    np.testing.assert_allclose(1.4 * b, 4000 * i, atol=1e-10, rtol=0)
    np.testing.assert_allclose(a + b + p, 1 + t, atol=1e-10, rtol=0)
    expected = 1 / 0.56 + (1 - 1 / 0.56) * (1 + 0.56 * 2 / 512) ** (-np.arange(513))
    np.testing.assert_allclose(a + b, expected, atol=1e-10, rtol=0)


def test_blind_spots_at_profile_endpoints_and_in_a_weak_direction():
    def prediction(q):
        x = q[0]
        signal = x + 0.2 * x**3 * (1.95996398454**2 - x * x)
        return cx.PartitionPrediction(signal.reshape(1, 1), jnp.eye(1), q, q[None], True)

    model = _Model(
        prediction,
        np.zeros((1, 1)),
        lambda x: (x, jnp.eye(1)),
        1e-7,
        1e-7,
        100,
        cx.ReductionLimits(0.05, 0.2, 0.1, 0.1, 0.1, 1.0, 0.5, 0.2),
    )
    fit = model.fit(np.zeros(1), [0], interior=True)
    drift = fit.penalties - fit.anchors[0] ** 2
    np.testing.assert_allclose(drift[[0, 3]], 0.0, atol=1e-12)
    assert min(drift[1:3]) > 1.4
    A = np.array([[1.0, 1.0], [0.0, 1e-5]])
    B = np.array([[1.0, 1.0], [0.0, 0.0]])
    assert _relative(A, B, 1e-7) == pytest.approx(1.0)


def test_exchange_probe_preserves_equilibrium_and_time_units():
    # A <=> B at constant total. Multiplying both rates changes the decay
    # eigenvalue but leaves the limiting B fraction at 2/5.
    def observe(grid, times, y, q, s, r):
        b = y[:, 1:2]
        return cx.PartitionPrediction(b[1:-1], jnp.eye(1), b, b[-1:], True)

    for unit in (1.0, 1000.0):
        model = cx.KineticDiscovery(
            [[-1.0], [1.0]],
            lambda t, y, q: (2 * y[:1] / unit, 3 * y[1:] / unit),
            np.array([1.0, 0.0]),
            lambda grid: np.linspace(0.0, unit, 11),
            cx.BackwardEuler(),
            observe,
            unit,
            0.1,
            2.0,
        )
        times, trajectory, probe = model._kernels((1, 10))
        q = np.array([0.0])
        ok, (_, _, decay, _, _) = trajectory(q, times)
        assert ok
        np.testing.assert_allclose(decay[:, 2] * unit, 5.0)
        for multiplier in (1.0, 2.0, 10.0):
            ok, readings, validation = probe(q, np.array([1.0, 1.0, multiplier]))
            assert ok
            exact = 0.4 * (1.0 - (1 + 0.5 * multiplier) ** (-np.arange(1, 11)))
            np.testing.assert_allclose(np.vstack([readings, validation]).ravel(), exact, atol=1e-11)
