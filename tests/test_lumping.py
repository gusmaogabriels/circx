"""A closed stiff network, an independent inventory solve and its exact derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx

jax.config.update("jax_enable_x64", True)

EDGES = [(0, 1, 0), (1, 0, 1), (0, 2, 2), (1, 2, 2)]
CHANNELS = [[2, 2, 0], [0, 0, 1]]


def test_closed_replay_sensitivity_and_time_refinement():
    # A <=> B with equally fast exits A -> P and B -> P.
    model = cx.lump_unimolecular(EDGES, CHANNELS)
    assert model.groups == ((0, 1), (2,)) and model.inactive_rates == (0, 1)
    y = np.array([0.7, 0.2, 0.1])
    k = jnp.array([2000.0, 3000.0, 1.3])
    problem = cx.ODEProblem(model.rhs, model.aggregate(y))
    method = cx.BackwardEuler(root_atol=1e-12, root_rtol=1e-12)

    def read(rates, times):
        result = cx.simulate(problem, rates, grid=times, method=method)
        return model.observe(result.states), result.success

    solve = jax.jit(read)
    errors = []
    for n in (8, 16):
        grid = jnp.linspace(0.0, 1.0, n + 1)
        signals, ok = solve(k, grid)
        assert bool(ok)
        a, b, c = map(float, k)
        A = np.array([[-a - c, b, 0], [a, -b - c, 0], [c, c, 0]])
        full = [y]
        for _ in range(n):
            full.append(np.linalg.solve(np.eye(3) - A / n, full[-1]))
        np.testing.assert_allclose(
            signals, np.asarray(full) @ np.transpose(CHANNELS), atol=2e-12, rtol=0
        )
        np.testing.assert_allclose(signals[:, 0] / 2 + signals[:, 1], 1.0, atol=2e-12, rtol=0)
        errors.append(abs(float(signals[-1, 1]) - (1 - 0.9 * np.exp(-c))))
    assert errors[1] < 0.55 * errors[0]

    def product(rates):
        return read(rates, grid)[0][-1, 1]

    # The derivative of the discrete solution includes the backward Euler factor.
    ref = np.array([0.0, 0.0, 0.9 * (1 + c / n) ** (-n - 1)])
    for mode in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jax.jit(mode(product))(k), ref, rtol=1e-11, atol=1e-13)
    curvature = -(n + 1) * ref[2] / (n + c)
    np.testing.assert_allclose(
        jax.jit(jax.hessian(product))(k), np.diag([0.0, 0.0, curvature]), rtol=1e-11, atol=1e-13
    )


def test_refinement_detects_hidden_independent_rate_and_distinguishable_channel():
    # Two exit rates that agree only at the fit cannot be tied by the reducer.
    independent = EDGES[:-1] + [(1, 2, 3)]
    groups = [(0, 1), (2,)]
    with pytest.raises(ValueError, match="outflows"):
        cx.lump_unimolecular(independent, CHANNELS, groups=groups)
    assert len(cx.lump_unimolecular(independent, CHANNELS).groups) == 3
    with pytest.raises(ValueError, match="observation"):
        cx.lump_unimolecular(EDGES, [[1, 0, 0]], groups=groups)
    # Distinguishing species 4 separates 2 and 3, then 0 and 1.
    chain = [(0, 2, 0), (1, 3, 0), (2, 4, 1)]
    # Neither 1 nor 3 ever reaches 4, so their sum stays closed.
    refined = cx.lump_unimolecular(chain, [[0, 0, 0, 0, 1]])
    assert refined.groups == ((0,), (1, 3), (2,), (4,))


def test_multiplicity_group_order_and_zero_external_traffic():
    groups = [(2,), (1, 0)]
    with pytest.raises(ValueError, match="outflows"):
        cx.lump_unimolecular(EDGES + [EDGES[2]], CHANNELS, groups=groups)
    model = cx.lump_unimolecular(EDGES + EDGES[2:], CHANNELS, groups=groups)
    z = model.aggregate(jnp.array([0.75, 0.25, 0.0]))
    np.testing.assert_array_equal(z, [0.0, 1.0])
    np.testing.assert_array_equal(model.observe(z), [2.0, 0.0])
    np.testing.assert_array_equal(model.rhs(0.0, z, jnp.array([0.0, 0.0, 2.0])), [4.0, -4.0])
    closed = cx.lump_unimolecular(EDGES, [[1.0, 1.0, 1.0]])
    assert closed.inactive_rates == (0, 1, 2)
    rhs = jax.jit(closed.rhs)
    np.testing.assert_array_equal(rhs(0.0, jnp.ones(1), jnp.ones(3)), [0.0])
    assert jnp.isnan(rhs(0.0, jnp.ones(1), jnp.array([1.0, -1.0, 1.0]))).all()
    with pytest.raises(ValueError, match="partition"):
        cx.lump_unimolecular(EDGES, CHANNELS, groups=[(0, 0), (1, 2)])
    with pytest.raises(ValueError, match="channel"):
        cx.lump_unimolecular(EDGES, [[2**53, 2**53 + 1, 0.0]])
    with pytest.raises(ValueError, match="contiguous"):
        cx.lump_unimolecular([(0, 1, 2)], CHANNELS)
