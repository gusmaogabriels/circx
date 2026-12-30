"""Synthetic controls for algebraic elimination within fixed and searched partitions."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import root

import circx as cx
from circx.core.integration import finite_rate
from examples.inverse_reduction import experiment, run

jax.config.update("jax_enable_x64", True)

# One mobile species, five intermediates on pool 1 and one on pool 2.
M = np.array(
    [
        [-1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, -1, 0, 0],
        [0, 0, 1, 0, 1, 0, 0],
        [0, 0, 0, 1, 0, -1, 0],
        [0, 0, 0, 0, 0, 1, -1],
        [0, 0, 0, 0, 1, 0, 1],
        [0, 2, 0, 0, 0, 1, 1],
    ]
)
POOLS = np.array([[0, 1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 1]])
METHOD = cx.BackwardEuler(root_atol=1e-13, root_rtol=1e-13, constraint_atol=1e-12)


def direct_rates(t, y, q):
    x, a, b, c, d, e, h = y
    v, u = 0.5 - sum(y[1:6]), 0.5 - h
    k = 1 + q * t
    return np.array(
        [
            4 * (x * v - a),
            2 * (u * u - h * h),
            0.1 * v - b,
            0.6 * v - 6 * c,
            k * (a * v - b * e),
            2 * (c * u - d * h),
            4 * (d * u - e * h),
        ]
    )


def reference(times, q):
    """Solve the original seven physical equations at each endpoint independently."""
    initial = root(
        lambda z: M[1:] @ direct_rates(0.0, np.r_[1.0, z], q),
        [0.09, 0.03, 0.01, 0.02, 0.05, 0.25],
        tol=1e-12,
    )
    states = [np.r_[1.0, initial.x]]
    for t, h in zip(times[1:], np.diff(times), strict=True):

        def residual(y):
            r = M @ direct_rates(t, y, q)
            return np.r_[y[0] - states[-1][0] - h * r[0], r[1:]]

        sol = root(residual, states[-1], tol=1e-12)
        assert np.linalg.norm(sol.fun, np.inf) < 1e-13
        states.append(sol.x)
    return np.array(states)


def cycle(initial, permute=False):
    cols = np.array([3, 2, 4, 6, 5, 0, 1]) if permute else np.arange(7)
    rows = np.array([3, 6, 1, 2, 0, 4, 5]) if permute else np.arange(7)
    signs = np.array([-1, 1, 1, -1, 1, 1, -1]) if permute else np.ones(7)

    def coefficients(t, q):
        k = 1 + q * t
        f = jnp.array([4, 2, 0.1, 0.6, k, 2, 4])[cols]
        b = jnp.array([4, 2, 1, 6, k, 2, 4])[cols]
        return jnp.where(signs > 0, f, b), jnp.where(signs > 0, b, f)

    matrix = M[rows][:, cols] * signs
    law = cx.RouteMassAction(matrix, coefficients, pools=POOLS[:, rows], capacities=[0.5, 0.5])
    part = cx.chemical_dae(matrix, law, initial[rows], pssh_species=np.flatnonzero(rows))
    return part, np.argsort(rows)


@pytest.mark.parametrize("permuted", [False, True])
def test_route_vs_independent_full_balance(permuted, monkeypatch):
    # Disable the fallback so that successful comparisons require the smaller solve.
    solve = finite_rate._solve_with_diagnostics

    def only_small(residual, initial, *args):
        if initial.size == 7:
            return jnp.full_like(initial, jnp.nan), {"newton_steps": jnp.array(0.0)}
        assert initial.size == 2
        return solve(residual, initial, *args)

    monkeypatch.setattr(finite_rate, "_solve_with_diagnostics", only_small)
    t = np.linspace(0, 1, 9)
    expected = reference(t, 0.4)
    part, order = cycle(expected[0], permuted)
    assert part.problem.elimination.size == 1
    sol = jax.jit(lambda q: cx.simulate(part.problem, q, grid=t, method=METHOD))(0.4)
    assert sol.success
    states = np.asarray(part.species_states(sol.states))[:, order]
    np.testing.assert_allclose(states, expected, atol=2e-11, rtol=0)
    assert np.min(states) >= 0 and np.max(states @ POOLS.T) <= 0.5
    for time, y in zip(t, states, strict=True):
        r = direct_rates(time, y, 0.4)
        np.testing.assert_allclose(
            r, r[0] * np.array([1, 1, -1, -1, 1, -1, -1]), atol=2e-12, rtol=0
        )


def test_route_tangents_and_grid():
    t = np.linspace(0, 1, 9)
    part, _ = cycle(reference(t, 0.4)[0])

    def endpoint(q):
        return cx.simulate(part.problem, q, grid=t, method=METHOD).states[-1]

    h = 1e-5
    fd = (reference(t, 0.4 + h)[-1] - reference(t, 0.4 - h)[-1]) / (2 * h)
    tangent = jax.jit(jax.jacfwd(endpoint))(0.4)
    np.testing.assert_allclose(tangent, fd, rtol=2e-7, atol=1e-10)
    weight = jnp.arange(1.0, 8.0)
    np.testing.assert_allclose(
        jax.grad(lambda q: weight @ endpoint(q))(0.4), weight @ tangent, rtol=2e-10
    )
    finer = reference(np.linspace(0, 1, 17), 0.4)[-1]
    fine = reference(np.linspace(0, 1, 33), 0.4)[-1]
    assert np.linalg.norm(fine - finer) < 0.6 * np.linalg.norm(finer - reference(t, 0.4)[-1])


def test_automatic_joint_partition():
    model = experiment(True, routes=True)
    for eq in [(), (0,)]:
        # This model has an arbitrary transport callback for the inlet.
        assert model._partition((2,), eq).problem.elimination is None
        closed = replace(model, transport=None)
        assert closed._partition((2,), eq).problem.elimination.size == 0
    assert model._partition((), (0,)).problem.elimination.size == 0
    fit = run(automatic=True, prefill=True, routes=True)
    assert [t.added for t in fit.trials] == [("PSSH", 2), ("QE", 0)]
    assert fit.pssh_species == (2,) and fit.equilibrium_reactions == (0,)
    np.testing.assert_allclose(fit.trials[-1].fits[-1].targets, [1.4, 1.02], rtol=0.005)


def test_inconsistent_initial_sites_and_unsupported_partition():
    part, _ = cycle(np.ones(7))
    assert not cx.simulate(part.problem, 0.4, grid=[0.0, 0.1]).success
    assert not cx.simulate(replace(part.problem, elimination=None), 0.4, grid=[0.0, 0.1]).success
    law = cx.RouteMassAction(
        M, lambda t, q: (jnp.ones(7), jnp.ones(7)), pools=POOLS, capacities=[0.5, 0.5]
    )
    assert cx.chemical_dae(M, law, np.zeros(7), pssh_species=[6]).problem.elimination is None
    with pytest.raises(ValueError, match="must match"):
        cx.chemical_dae(-M, law, np.zeros(7))


def test_original_constraints_veto_a_bad_lift():
    part = replace(experiment(True, routes=True), transport=None)._partition((2,), ())
    problem = part.problem

    def wrong(t, x, q, flux, constraint):
        # Finite, positive and unrelated to the true intermediate balance.
        return jnp.ones(1), flux

    corrupt = replace(problem, elimination=problem.elimination._replace(lift=wrong))
    args = np.log([1.4, 1.02])
    times = np.linspace(0.0, 0.2, 5)
    wanted = cx.simulate(replace(problem, elimination=None), args, grid=times)
    actual = cx.simulate(corrupt, args, grid=times)
    assert wanted.success and actual.success
    np.testing.assert_allclose(actual.states, wanted.states, atol=1e-13)
    assert np.all(actual.newton_steps > wanted.newton_steps)
    assert not cx.simulate(
        problem, args, grid=times, method=cx.BackwardEuler(newton_iters=0)
    ).success


def test_coupled_cells_recover_mobile_and_stationary_inventory():
    # In each cell I is fed at unit rate, with I -> P. Only P exchanges.
    M = np.array([[1, -1], [0, 1]])
    law = cx.RouteMassAction(M, lambda t, q: (jnp.array([1.0, 100.0]), jnp.zeros(2)))

    def flow(t, y, q):
        return jnp.zeros_like(y).at[:, 1].set(q * (y[::-1, 1] - y[:, 1]))

    def observe(grid, t, y, q, species, reactions):
        return cx.PartitionPrediction(y[:, :, 1], jnp.eye(2), t, y[-1:], True)

    model = cx.SpatialDiscovery(
        M,
        law,
        lambda g: np.array([[0.01, 1.0], [0.01, 0.0]]),
        lambda g: jnp.linspace(0.0, 1.0, 9),
        METHOD,
        observe,
        1.0,
        0.1,
        10.0,
        transport=flow,
    )
    predict = model((2, 8), (0,), ())
    result = predict(0.5)
    assert result.success
    a, b = result.readings.T
    np.testing.assert_allclose(a + b, 1 + 2 * np.linspace(0, 1, 9), atol=1e-12, rtol=0)
    np.testing.assert_allclose(a - b, 1.125 ** (-np.arange(9, dtype=float)), atol=1e-12, rtol=0)
    grad = jax.grad(lambda q: predict(q).readings[-1, 0])(0.5)
    np.testing.assert_allclose(grad, -(1.125**-9), atol=1e-12, rtol=0)


def test_dimer_route_without_a_vacancy_tree():
    # x <-> B <-> C, 2 C -> sink. At steady B,C, r1=r2=2*r3.
    matrix = np.array([[-1, 0, 0], [1, -1, 0], [0, 1, -2]])
    law = cx.RouteMassAction(
        matrix, lambda t, q: (jnp.array([1.0, 2.0, 1.0]), jnp.array([1.0, 1.0, 0.0]))
    )
    part = cx.chemical_dae(matrix, law, np.array([1.0, 0.5, 0.5]), pssh_species=(1, 2))
    assert part.problem.elimination.size == 1
    times = np.linspace(0.0, 1.0, 17)
    run = cx.simulate(part.problem, (), grid=times, method=METHOD)
    assert run.success
    x, b, c = run.states.T
    np.testing.assert_allclose(c, (np.sqrt(1 + 48 * x) - 1) / 12, atol=1e-11, rtol=0)
    np.testing.assert_allclose(x - b, 2 * c**2, atol=1e-11, rtol=0)
    np.testing.assert_allclose(np.diff(x), -np.diff(times) * 2 * c[1:] ** 2, atol=1e-11, rtol=0)


def test_steady_species_with_transport_stays_on_initial_branch():
    # Two attracting roots at I=1 and I=1/4+q. A tangent solve starting
    # at zero hits the latter exactly when q=0, despite starting at I=1.
    matrix = [[1], [-1]]
    law = cx.RouteMassAction(matrix, lambda t, q: (jnp.ones(1), jnp.zeros(1)))

    def source(t, y, q):
        i = y[1]
        return jnp.array([0., i + (0.25 + q - i) * (i*i - 0.25) * (i*i - 1)])

    part = cx.chemical_dae(matrix, law, [0., 1.], pssh_species=[1], transport=source)
    assert part.problem.elimination is None
    times = jnp.linspace(0., 1., 9)

    def run(q):
        result = cx.simulate(part.problem, q, grid=times)
        return jnp.where(result.success, part.species_states(result.states), jnp.nan)

    y, dy = jax.jit(lambda q: jax.jvp(run, (q,), (1.,)))(0.)
    np.testing.assert_allclose(y[:, 0], times, atol=1e-13, rtol=0)
    np.testing.assert_allclose(y[:, 1], 1., atol=1e-13, rtol=0)
    np.testing.assert_allclose(dy, 0., atol=1e-13, rtol=0)
    assert abs(jax.grad(lambda q: run(q)[-1, 0])(0.)) < 1e-13
