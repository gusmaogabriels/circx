"""Public index-one DAE checks for coupled endpoints, consistency and sensitivities."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as crx


jax.config.update('jax_enable_x64', True)
pytestmark = pytest.mark.verification
METHOD = crx.BackwardEuler(root_atol=2e-15, root_rtol=2e-15, constraint_atol=2e-15)
TIMES = np.array([.2, .4, .8, 1.2, 2.])
DATA = np.array([.78, .62, .43, .27, .19])
SIGMA = .03


def problem():
    return crx.DAEProblem(lambda t, x, z, k: -k*z, lambda t, x, z, k: z-x*x,
                          jnp.ones(1), jnp.ones(1))


def discrete_oracle(grid, k):
    """Positive quadratic BE root and its first two implicitly differentiated equations."""
    x, dx, ddx = 1., 0., 0.
    history = [[x, dx, ddx]]
    for h in np.diff(grid):
        x = 2*x/(1+np.sqrt(1+4*h*k*x))
        divisor = 1+2*h*k*x
        dx = (dx-h*x*x)/divisor
        ddx = (ddx-4*h*x*dx-2*h*k*dx*dx)/divisor
        history.append([x, dx, ddx])
    x, dx, ddx = np.array(history).T
    return (np.column_stack((x, x*x)), np.column_stack((dx, 2*x*dx)),
            np.column_stack((ddx, 2*(dx*dx+x*ddx))))


def loss(z):
    return .5*jnp.sum(((z-DATA)/SIGMA)**2)


@pytest.mark.gradient
@pytest.mark.parametrize('k', [.7, 1.4])
def test_coupled_history_derivatives_and_observed_hessian(k):
    grid = np.linspace(0, 2, 101)
    rows = np.rint(TIMES*50).astype(int)
    dae = problem()
    solve = jax.jit(lambda d, p: crx.simulate(d, p, grid=grid, method=METHOD))
    result = solve(dae, k)
    assert result.success and result.step_success.all()
    assert np.all(np.asarray(result.residual_norm) <= 1)
    state, first, second = discrete_oracle(grid, k)
    np.testing.assert_allclose(result.states, state, rtol=0, atol=1e-12)
    x, z = np.asarray(result.states).T
    np.testing.assert_allclose(z, x*x, rtol=0, atol=float(METHOD.constraint_atol))
    np.testing.assert_allclose(np.diff(x), -np.diff(grid)*k*z[1:], rtol=0, atol=4e-15)

    trajectory = lambda p: solve(dae, p).states
    parameter = jnp.asarray(k)
    np.testing.assert_allclose(jax.jacfwd(trajectory)(parameter), first, rtol=0, atol=2e-12)
    np.testing.assert_allclose(jax.jacfwd(jax.jacfwd(trajectory))(parameter), second,
                               rtol=0, atol=3e-12)
    objective = lambda p: loss(trajectory(p)[rows, 1])
    z, dz, ddz = state[rows, 1], first[rows, 1], second[rows, 1]
    residual = z-DATA
    expected_gradient = np.dot(residual, dz)/SIGMA**2
    expected_hessian = (np.dot(dz, dz)+np.dot(residual, ddz))/SIGMA**2
    np.testing.assert_allclose(objective(parameter), .5*np.dot(residual,residual)/SIGMA**2, atol=4e-11, rtol=0)
    np.testing.assert_allclose(jax.jacrev(objective)(parameter), expected_gradient, atol=8e-11, rtol=0)
    np.testing.assert_allclose(jax.jacfwd(jax.jacrev(objective))(parameter), expected_hessian,
                               atol=2e-10, rtol=0)


def test_checkpoint_errors_converge_at_first_order():
    dae = problem()
    k = 1.4
    exact = 1/(1+k*TIMES)
    exact_state = np.column_stack((exact, exact**2))
    prev_error = None
    for n in [100, 200, 400]:
        grid = np.linspace(0, 2, n+1)
        result = crx.simulate(dae, k, grid=grid, method=METHOD)
        assert bool(result.success)
        samples = np.asarray(result.states)[np.rint(TIMES*n/2).astype(int)]
        error = np.max(np.abs(samples-exact_state), axis=0)
        if prev_error is not None:
            order = np.log2(prev_error/error)
            assert np.all((.94 < order) & (order < 1.04)), order
        prev_error = error


def test_vector_constraints_time_parameters_and_consistent_initial_sensitivity():
    # The two algebraic rows are coupled, with dimensions nx=1 and nz=2.
    grid = np.array([0., .14, .47, 1.03])
    rate, slope = .8, .35
    def run(beta):
        def constraint(t, x, z, p):
            return jnp.stack((z[0]+z[1]-x[0]-p['slope']*t, z[0]-z[1]-p['beta']*x[0]))
        dae = crx.DAEProblem(lambda t, x, z, p: -p['rate']*z[:1], constraint,
                             jnp.ones(1), jnp.stack(((1+beta)/2, (1-beta)/2)))
        return crx.simulate(dae, {'beta': beta, 'slope': slope, 'rate': rate}, grid=grid,
                            method=replace(METHOD, constraint_atol=jnp.array([2e-15, 3e-15])))
    def reference(beta):
        x = 1.
        states = []
        for j, t in enumerate(grid):
            if j:
                h = t-grid[j-1]
                x = (x-h*rate*slope*t/2)/(1+h*rate*(1+beta)/2)
            states.append(jnp.stack((x, ((1+beta)*x+slope*t)/2, ((1-beta)*x+slope*t)/2)))
        return jnp.stack(states)
    beta = jnp.asarray(.4)
    result = run(beta)
    assert bool(result.success)
    np.testing.assert_allclose(result.states, reference(beta), rtol=0, atol=2e-14)
    np.testing.assert_allclose(jax.jacfwd(lambda b: run(b).states)(beta),
                               jax.jacfwd(reference)(beta), rtol=0, atol=2e-14)


@pytest.mark.parametrize('mode', ['inconsistent', 'singular', 'invalid_bound'])
def test_invalid_initial_is_rejected_even_without_steps(mode):
    dae = problem()
    method = METHOD
    if mode == 'inconsistent':
        dae = replace(dae, initial_z=jnp.array([1.01]))
    elif mode == 'singular':
        dae = replace(dae, constraint=lambda t, x, z, k: (z-x*x)**2)
    else:
        method = replace(method, constraint_atol=0.)
    def run(k):
        return crx.simulate(dae, k, grid=[0.], method=method)
    result = run(.7)
    assert not bool(result.success) and result.step_success.size == 0
    assert np.isnan(np.asarray(result.states)).all()
    assert np.isnan(jax.jacfwd(lambda k: run(k).states)(.7)).all()


@pytest.mark.parametrize('mode', ['singular_constraint', 'singular_step', 'inadmissible'])
def test_failed_step_preserves_prefix_and_invalidates_suffix(mode):
    dae = crx.DAEProblem(lambda t, x, z, p: jnp.zeros_like(x),
                         lambda t, x, z, p: z-x, jnp.zeros(1), jnp.zeros(1))
    grid = [0., .25, 1.25, 1.5]
    if mode == 'singular_constraint':
        dae = replace(dae, constraint=lambda t, x, z, p: (1.25-t)*(z-x))
    elif mode == 'singular_step':
        dae = replace(dae, rhs=lambda t, x, z, p: z)
    else:
        dae = replace(dae, admissible=lambda t, x, z, p: t < 1.)
    result = crx.simulate(dae, .7, grid=grid, method=METHOD)
    np.testing.assert_array_equal(result.step_success, [True, False, False])
    assert not bool(result.success)
    np.testing.assert_array_equal(result.states[:2], np.zeros((2,2)))
    assert np.isnan(result.states[2:]).all()
    assert result.newton_steps[-1] == 0


def test_regular_step_fails_when_newton_budget_cannot_solve_it():
    result = crx.simulate(problem(), .7, grid=[0., .1, .2],
                          method=replace(METHOD, newton_iters=0))
    assert not bool(result.success)
    np.testing.assert_array_equal(result.states[0], [1., 1.])
    np.testing.assert_array_equal(result.step_success, [False, False])
    assert np.isnan(result.states[1:]).all()


@pytest.mark.parametrize(('changes', 'error'), [
    ({'initial_z': jnp.ones((1, 1))}, ValueError),
    ({'initial_z': jnp.ones(0)}, ValueError),
    ({'initial_z': jnp.ones(1, dtype=jnp.float32)}, TypeError),
    ({'constraint': lambda t, x, z, p: z[0]}, TypeError),
    ({'constraint': lambda t, x, z, p: z.astype(jnp.float32)}, TypeError),
    ({'rhs': lambda t, x, z, p: jnp.concatenate((x,z))}, TypeError),
    ({'admissible': lambda t, x, z, p: x > 0}, TypeError),
])
def test_blocks_and_callbacks_reject_invalid_contracts(changes, error):
    with pytest.raises(error):
        crx.simulate(replace(problem(), **changes), .7, grid=[0., .1], method=METHOD)
