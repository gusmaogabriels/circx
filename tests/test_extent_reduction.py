"""Independent controls for extent relations and selected chemical manifolds."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx


jax.config.update("jax_enable_x64", True)
pytestmark = pytest.mark.verification


def test_two_cells_transport_and_unseen_reversible_exchange():
    # Species A, B and immobile surface X. Only A crosses the common face.
    matrix = jnp.array([[-1, 1], [0, 0], [1, -1]])
    transport = jnp.array([[[-4., 0., 0.]], [[4., 0., 0.]]])
    increments = jnp.array([[[3., 2.]], [[4., 6.]]])
    states = jnp.array([[[10., 1., 5.], [5., 1., 6.]], [[2., 3., 4.], [8., 3., 2.]]])
    check = jax.jit(jax.vmap(circx.extent_balance, in_axes=(None, 0, 0, 0)))
    out = check(matrix, states, transport, increments)
    np.testing.assert_array_equal(out.residual, 0)
    np.testing.assert_array_equal(out.transport.sum(axis=0), 0)
    np.testing.assert_array_equal(out.chemistry[:, 0, :], [[-1, 0, 1], [2, 0, -2]])
    np.testing.assert_array_equal(check(matrix, states, transport, increments+50).residual, 0)
    assert np.max(np.abs(check(matrix, states, 0*transport, increments).residual)) == 4


def test_multireaction_lump_original_columns_and_independent_replay():
    # Three named reactions span two dimensions. No two are proportional.
    def rates(a, b):
        return np.column_stack((a, b, a+b))
    x = rates(np.array([1., 2, 1, 4]), np.array([3., 1, 2, 2]))
    matrix = jnp.array([[-1., 0, 1], [1., -1, 0], [0., 1, -1]])
    plan = jax.jit(circx.fit_rate_lumping)(x, atol=1e-10, rtol=1e-10)
    assert plan.valid and np.sum(plan.retained) == 2
    assert np.count_nonzero(np.abs(plan.coefficients[~plan.retained]) > 1e-10) == 2
    new = rates(np.array([.3, 2.]), np.array([1.3, 4.]))
    np.testing.assert_allclose(plan.reconstruct(new), new, atol=1e-12)
    np.testing.assert_allclose(new @ plan.effective_stoichiometry(matrix).T,
                               new @ matrix.T, atol=1e-12)
    np.testing.assert_allclose(np.ones(3) @ plan.effective_stoichiometry(matrix), 0, atol=1e-14)
    dt = jnp.array([.02, .1])
    def replay(rows):
        return circx.replay_rate_lumping(plan, matrix, rows*dt[:, None], dt,
                                         rate_atol=1e-8, inventory_atol=1e-9)
    assert jax.jit(replay)(new).passed
    new[-1, 2] += 2  # A forcing change breaks the learned combination.
    rejected = jax.jit(replay)(new)
    assert not rejected.passed and np.max(np.abs(rejected.inventory_error[-1])) > .01


def test_constant_throughput_dormancy_and_uncentred_relation():
    x = np.arange(1., 6.)
    data = np.column_stack((x, x+2, np.zeros_like(x)))
    fit = circx.fit_rate_lumping(data, atol=1e-10, rtol=0.)
    np.testing.assert_array_equal(fit.retained, [True, True, False])
    flat = circx.fit_rate_lumping(jnp.ones((5, 3)), atol=.01, rtol=0.)
    assert flat.valid and flat.retained.sum() == 1
    zero = circx.fit_rate_lumping(jnp.zeros((5, 3)), atol=.01, rtol=0.)
    assert zero.valid and not zero.retained.any()
    assert not circx.fit_rate_lumping(jnp.full((2, 2), jnp.nan), atol=.01, rtol=0.).valid
    assert not circx.replay_rate_lumping(zero, jnp.eye(3), jnp.ones((1, 3)),
                                         jnp.array([0.]), rate_atol=10., inventory_atol=10.).passed


def screen(matrix, rates, y0, *, species=(), eq=(), flow=None, fraction=.01):
    return circx.make_partition_screen(
        matrix, rates, jnp.array(y0, dtype=float), pssh_species=species,
        equilibrium_reactions=eq, transport=flow, state_scales=np.ones(len(y0)),
        max_accumulation_rate=.1, min_chemical_throughput=.01,
        min_exchange_rate=.01, balance_fraction=fraction, min_decay_times=10.)


def test_two_qe_steps_require_active_balanced_exchange_on_each():
    matrix = [[-1., 0.], [1., -1.], [0., 1.]]
    def rates(t, y, k):
        return k*y[:2], k*y[1:]
    _, assess = screen(matrix, rates, [1., 1., 1.], eq=[0, 1])
    states = jnp.array([[1., 1., 1.], [2., 1., 2.], [0., 0., 0.]])
    result = jax.jit(jax.vmap(assess, in_axes=(None, 0, None, None)))(0., states, 100., 1.)
    np.testing.assert_array_equal(result.passed, [True, False, False])
    np.testing.assert_allclose(result.qe_decay, 100., atol=1e-11)
    assert not assess(0., states[0], 1., 1.).passed
    assert not assess(0., states[0], 100., .005).passed  # Faster feed change.


def test_pssh_branched_flux_balance_and_front():
    # Three finite, unidirectional routes produce or consume intermediate B.
    matrix = [[0., 0., 0.], [1., 1., -1.]]
    def rates(t, y, p):
        return jnp.array([30., 70., 100.*y[1]]), jnp.zeros(3)
    _, assess = screen(matrix, rates, [1., 1.], species=[1],
                       flow=lambda t, y, p: jnp.array([0., p]))
    passed = jax.jit(assess)(0., jnp.array([1., 1.]), 0., 1.)
    assert passed.passed and passed.pssh_decay == 100.
    front = assess(0., jnp.array([1., 1.]), 5., 1.)
    assert not front.passed and front.chemistry[1] == 0 and front.accumulation[1] == 5
    # In the new stationary balance, flow and chemistry are individually nonzero.
    steady = assess(0., jnp.array([1., 1.05]), 5., 1.)
    assert steady.passed and steady.chemistry[1] == -5
    _, flat = screen(matrix, lambda t, y, p: (jnp.array([30., 70., 100.]), jnp.zeros(3)),
                     [1., 1.], species=[1])
    assert not flat(0., jnp.ones(2), None, 1.).passed  # Balanced but no restoring kinetics.


@pytest.mark.gradient
def test_combined_partition_in_open_reactor_against_exact_finite_rate_history():
    # A <=> B, C -> P. Flow feeds A and C. C stays at a fast flow/reaction balance.
    matrix = [[-1., 0.], [1., 0.], [0., -1.], [0., 1.]]
    def rates(t, y, p):
        return jnp.array([500*y[0], 250*y[2]]), jnp.array([500*y[1], 0.])
    def flow(t, y, feed):
        return jnp.array([feed, 0., 1., 0.])
    y0 = jnp.array([1., 1., .004, 0.])
    part, assess = screen(matrix, rates, y0, species=[2], eq=[0], flow=flow)
    grid = np.array([0., .01, .1, .4])
    def solve(feed):
        result = circx.simulate(part.problem, feed, grid=grid, method=circx.BackwardEuler())
        return part.species_states(result.states), result.success
    reduced, success = solve(1.)
    assert success
    d = -np.expm1(-1000*grid)/1000
    full = np.column_stack((1+(grid+d)/2, 1+(grid-d)/2, np.full_like(grid, .004), grid))
    np.testing.assert_allclose(reduced, full, rtol=0, atol=.000501)
    checks = jax.jit(jax.vmap(assess, in_axes=(0, 0, None, None)))(grid, full, 1., 1.)
    assert checks.passed.all()
    np.testing.assert_allclose(checks.chemistry[:, 2], -1)
    np.testing.assert_allclose(checks.accumulation[:, 2], 0)
    grad = jax.grad(lambda feed: solve(feed)[0][-1, 1])(1.)
    assert abs(float(grad) - (grid[-1]-d[-1])/2) <= .000501


@pytest.mark.gradient
def test_frozen_lump_solves_three_parallel_routes_with_original_rate_indices():
    # A -> B, A -> C, A -> D with a shared A dependence and fixed ratios.
    matrix = np.vstack((-np.ones(3), np.eye(3)))
    factors = jnp.array([1., 2., 3.])
    training = jnp.array([.2, .5, .8])[:, None] * factors
    fit = circx.fit_rate_lumping(training, rtol=1e-10, atol=1e-12)
    assert fit.retained.sum() == 1
    def rates(t, state, k, indices):
        assert len(indices) == 1
        return k * state[0] * factors[np.asarray(indices)]
    source = circx.make_lumped_source(fit, matrix, rates)
    def rhs(t, state, k):
        return source(t, state, k) + jnp.array([1., 0., 0., 0.])
    full = circx.ODEProblem(lambda t,y,k: matrix @ (k*y[0]*factors) + jnp.array([1.,0.,0.,0.]),
                            jnp.array([1., 0., 0., 0.]))
    reduced = circx.ODEProblem(rhs, full.initial)
    grid = np.linspace(0., .2, 11)
    def run(problem, k):
        return circx.simulate(problem, k, grid=grid, method=circx.BackwardEuler())
    reference, candidate = run(full, 2.), run(reduced, 2.)
    assert reference.success and candidate.success
    np.testing.assert_allclose(candidate.states, reference.states, atol=1e-13)
    np.testing.assert_allclose(candidate.states.sum(axis=1), 1+grid, atol=1e-13)
    d_full = jax.grad(lambda k: run(full, k).states[-1, 3])(2.)
    d_reduced = jax.grad(lambda k: run(reduced, k).states[-1, 3])(2.)
    np.testing.assert_allclose(d_reduced, d_full, atol=1e-13)


def test_holdup_units_and_jit_multiple_pssh_species():
    # Two fast intermediate inventories in a cascade, with different physical scales.
    matrix = [[0., 0., 0.], [1., -1., 0.], [0., 1., -1.]]
    def rates(t, y, p):
        return jnp.array([10., 100*y[1], 120*y[2]]), jnp.zeros(3)
    _, assess = screen(matrix, rates, [1., .1, 1/12], species=[1, 2])
    result = jax.jit(assess)(0., jnp.array([1., .1, 1/12]), None, 1.)
    assert result.passed and result.pssh_decay > 10.
    assert not assess(0., jnp.array([1., .1, .1]), None, 1.).passed


def test_phase_boundary_activity_is_not_equilibrium_and_singular_closure_is_rejected():
    matrix = [[-1.], [1.]]
    def rates(t, y, p):
        return jnp.array([p*y[0]]), jnp.array([p*y[1]])
    _, assess = screen(matrix, rates, [1., 1.], eq=[0])
    assert not assess(0., jnp.zeros(2), 1e6, 1.).passed
    with pytest.raises(ValueError, match="independent columns"):
        screen([[-1., 1.], [1., -1.]], rates, [1., 1.], eq=[0, 1])


def test_transport_can_mask_two_independent_chemical_rates_as_one_apparent_path():
    # Two independently deposited species. Outflow masks their distinct signals.
    chemical_extents = jnp.array([[1., 3.], [4., 1.], [2., 2.]])
    accumulation = jnp.array([[.5, .5], [.2, .2], [.4, .4]])
    states = jnp.vstack((jnp.ones(2), 1+jnp.cumsum(accumulation, axis=0)))
    separate = circx.extent_balance(jnp.eye(2), states, accumulation-chemical_extents,
                                    chemical_extents)
    def rank(values):
        return circx.fit_rate_lumping(values, atol=1e-9, rtol=0.).retained.sum()
    assert rank(separate.accumulation) == 1
    assert rank(separate.chemistry) == 2
    np.testing.assert_allclose(separate.residual, 0., atol=1e-15)
