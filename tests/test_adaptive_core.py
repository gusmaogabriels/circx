import numpy as np
import jax
import jax.numpy as jnp
import pytest
import circx as cx
from circx.units import reference_scales

jax.config.update("jax_enable_x64", True)


def test_dimensional_ode_mass_and_sensitivity():
    scales = reference_scales(
        {"L": (1, 0), "v": (1, -1), "t": (0, 1), "D": (2, -1), "k": (0, -1)}, {"L": 10.0, "v": 2.0}
    )
    np.testing.assert_allclose(list(scales.values()), [10.0, 2.0, 5.0, 20.0, 0.2])
    prob = cx.mass_matrix_problem(
        lambda t, y, p: jnp.array([[2.0]]), lambda t, y, p: -p * y, jnp.array([10.0])
    )
    scaled = cx.nondimensionalize(prob, time_scale=scales["t"], state_scales=scales["L"])
    grid = np.linspace(0.0, 1.0, 9)
    choice = cx.simulate_adaptive(
        scaled, 0.4, grid=grid, atol=0.003, tangent=1.0, max_refinements=8
    )
    assert choice.success
    actual = cx.simulate(prob, 0.4, grid=choice.grid * 5)
    assert actual.success
    np.testing.assert_allclose(choice.solution.states * 10, actual.states, atol=1.0e-10)

    def signal(p):
        return cx.simulate(scaled, p, grid=choice.grid).states[-1, 0]

    np.testing.assert_allclose(jax.grad(signal)(0.4), -2.5 / np.e, atol=0.003)
    assert abs(signal(0.4) - 1 / np.e) < 0.003
    singular = cx.mass_matrix_problem(lambda t, y, p: jnp.zeros((1, 1)), prob.rhs, prob.initial)
    assert not cx.simulate(singular, 0.4, grid=grid).success


def test_forced_pulse_and_failed_budget():
    def rhs(t, y, p):
        return jnp.where((t > 0.471) & (t <= 0.473), 500.0, 0.0) - y

    prob = cx.ODEProblem(rhs, jnp.zeros(1))
    args = dict(grid=np.linspace(0, 1, 11), breakpoints=[0.471, 0.473], atol=0.001)
    coarse = cx.simulate_adaptive(prob, None, **args, max_refinements=1)
    assert not coarse.success and coarse.solution is None
    run = cx.simulate_adaptive(prob, None, **args)
    assert run.success
    assert 0.471 in run.grid and 0.473 in run.grid
    exact = 500 * np.exp(-0.527) * (-np.expm1(-0.002))
    assert abs(float(run.solution.states[-1, 0]) - exact) < 0.001
    with pytest.raises(ValueError):
        cx.simulate_adaptive(prob, None, grid=[0.0, 1.0], atol=0.1, breakpoints=[2.0])


def test_constraint_scaling_and_time_refinement():
    dae = cx.DAEProblem(
        lambda t, x, z, p: -z, lambda t, x, z, p: z - 2 * x, jnp.array([3.0]), jnp.array([6.0])
    )
    scaled = cx.nondimensionalize(
        dae, time_scale=0.5, state_scales=[3.0, 6.0], constraint_scales=6.0
    )
    r = cx.simulate_adaptive(scaled, None, grid=np.linspace(0, 1, 6), atol=0.005)
    assert r.success
    np.testing.assert_allclose(r.solution.states[:, 0], r.solution.states[:, 1], atol=1e-12)
    np.testing.assert_allclose(r.solution.states[:, 0], np.exp(-r.grid), atol=0.005)
    with pytest.raises(ValueError):
        cx.nondimensionalize(dae, time_scale=0.5, state_scales=[3.0, 6.0])


def test_spatial_refinement_retries_and_rejects_aliases():
    # Integral of x squared on [0,1] with a centred trapezoid per cell.
    def solve(nodes):
        return (
            None
            if len(nodes) == 3
            else np.r_[0.0, np.cumsum(np.diff(nodes) * (nodes[1:] ** 2 + nodes[:-1] ** 2) / 2)]
        )

    r = cx.refine_mesh(solve, lambda y, i: y[i], grid=[0, 0.5, 1], atol=0.001)
    assert r.success and abs(r.solution[-1] - 1 / 3) < 0.001 and np.isinf(r.changes[1])
    with pytest.raises(ValueError):
        cx.refine_mesh(solve, lambda y, i: y, grid=[0, 1], atol=0.1)
    assert not cx.refine_mesh(lambda x: None, lambda y, i: y, grid=[0, 1], atol=0.1).success


def test_reduction_requires_screen_and_observation_replay():
    M = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])

    def rates(t, y, k):
        return k * jnp.array([y[0], y[2]]), k * jnp.array([y[1], 0.0])

    args = dict(
        grid=np.linspace(0, 1, 65),
        horizon=1.0,
        transport=lambda t, y, k: jnp.array([1.0, 0.0, 0.01 * k + t, 0.0]),
        screen=dict(
            state_scales=np.ones(4),
            max_accumulation_rate=0.1,
            min_chemical_throughput=0.01,
            min_exchange_rate=0.01,
            balance_fraction=0.01,
            min_decay_times=10.0,
        ),
    )
    initial = jnp.array([1.0, 1.0, 0.01, 0.0])
    opts = dict(atol=0.002, candidates=[((2,), (0,))], **args)
    accepted = cx.select_partition(M, rates, initial, 1000.0, **opts)
    assert accepted.selected and accepted.selected.error <= 1
    rejected = cx.select_partition(M, rates, initial, 100.0, **opts)
    assert rejected.selected is None and rejected.trials[0].reason == "replay"
    assert isinstance(rejected.partition.problem, cx.ODEProblem)
    slow = cx.select_partition(M, rates, initial, 1.0, **opts)
    assert slow.trials[0].reason == "screen"
    auto = cx.select_partition(M, rates, initial, 1000.0, atol=0.002, **args)
    assert auto.selected and len(auto.trials) == 6


@pytest.mark.parametrize("algebraic", [True, False])
def test_integrated_exchange_is_visible_at_constant_composition(algebraic):
    y0 = jnp.ones(1)
    if algebraic:
        model = cx.DAEProblem(lambda t, x, z, p: z - x, lambda t, x, z, p: z - x, y0, y0)

        def rates(t, x, z, p):
            return p * jnp.concatenate((x, z))
    else:
        model = cx.ODEProblem(lambda t, x, p: 0.0 * x, y0)

        def rates(t, x, p):
            return p * jnp.concatenate((x, x))

    augmented = cx.with_integrals(model, rates, jnp.zeros(2))

    def measure(k):
        return cx.simulate(augmented, k, grid=[0.0, 0.1, 1.0, 2.0]).states[-1]

    np.testing.assert_allclose(measure(5.0), [1.0, 10.0, 10.0] + ([1.0] if algebraic else []))
    np.testing.assert_allclose(
        jax.jacfwd(measure)(5.0), [0.0, 2.0, 2.0] + ([0.0] if algebraic else [])
    )


def test_mixed_units_and_invalid_reference():
    dims = {"L": (1, 0), "D": (2, -1), "k": (0, -1), "time": (0, 1), "theta": (0, 0)}
    scales = reference_scales(dims, {"D": 2.0, "L": 4.0})
    assert scales["time"] == pytest.approx(8.0) and scales["theta"] == 1.0
    with pytest.raises(ValueError):
        reference_scales(dims, {"k": 1.0, "time": 1.0})
    with pytest.raises(ValueError):
        reference_scales(dims, {"D": -2.0, "L": 4.0})
