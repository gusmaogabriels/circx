"""Whole-history and derivative controls at the new public boundary."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import circx as crx
from circx.core.integration.finite_rate import finite_rate_integrate
from circx.models import prepare_spec

jax.config.update('jax_enable_x64', True)


def decay(t, y, p):
    del t
    return -p['rate']*y


def test_general_problem_jit_pytree_and_analytical_derivatives():
    grid = jnp.array([0., .1, .3, .9, 1.5])
    problem = crx.ODEProblem(decay, jnp.array([-2.]))
    run = jax.jit(lambda problem, p: crx.simulate(problem, p, grid=grid).states)
    rate = .7
    values = run(problem, {'rate': jnp.array(rate)})[:, 0]
    dt = np.diff(grid)
    factor = np.r_[1., np.cumprod(1/(1+rate*dt))]
    truth = -2*factor
    derivative = -truth*np.r_[0., np.cumsum(dt/(1+rate*dt))]
    np.testing.assert_allclose(values, truth, rtol=1e-11, atol=1e-13)
    for transform in (jax.jacfwd, jax.jacrev):
        actual = transform(lambda r: run(problem, {'rate': r})[:, 0])(jnp.array(rate))
        np.testing.assert_allclose(actual, derivative, rtol=1e-10, atol=1e-12)
    initial_jac = jax.jacfwd(lambda x: run(crx.ODEProblem(decay, x),
                                        {'rate': jnp.array(rate)}))(problem.initial)
    np.testing.assert_allclose(initial_jac[:, 0, 0], factor, rtol=1e-10)


@pytest.mark.parametrize('model,params,initial', [
    ('damped_oscillator', {'omega': 1.3, 'gamma': .2}, [1., -.2]),
    ('gas_batch', {'k': [.7, .2]}, [.8, .2]),
    ('gas_cstr', {'k': [.7, .2], 'dilution': .4, 'inlet': [.4, .6]}, [.8, .2]),
])
def test_registered_models_match_underlying_operator(model, params, initial):
    spec = {'model': model, 'parameters': params, 'initial': initial, 'grid': [0., .1, .3, .7]}
    problem, p, grid, method = prepare_spec(spec)
    result = crx.simulate(problem, p, grid=grid, method=method)
    direct = finite_rate_integrate(problem.rhs, problem.admissible, grid, problem.initial, p)
    assert bool(result.success)
    np.testing.assert_array_equal(result.states, direct.states)
    if model == 'damped_oscillator':
        matrix = np.array([[0.,1.],[-params['omega']**2,-2*params['gamma']]])
        forcing = np.zeros(2)
    else:
        kf, kr = params['k']
        dilution = params.get('dilution',0.)
        matrix = np.array([[-kf,kr],[kf,-kr]]) - dilution*np.eye(2)
        forcing = dilution*np.array(params.get('inlet',[0.,0.]))
    reference = [np.array(initial)]
    for dt in np.diff(np.asarray(grid)):
        reference.append(np.linalg.solve(np.eye(2)-dt*matrix, reference[-1]+dt*forcing))
    np.testing.assert_allclose(result.states, reference, rtol=1e-9, atol=1e-11)


def test_public_failure_and_unsupported_method_are_explicit():
    problem = crx.ODEProblem(decay, jnp.array([1.]))
    result = crx.simulate(problem, {'rate': .7}, grid=jnp.array([0., 1.]),
                          method=crx.BackwardEuler(newton_iters=0))
    assert not bool(result.success)
    assert np.isfinite(result.states[0]).all() and np.isnan(result.states[1]).all()
    with pytest.raises(TypeError, match='BackwardEuler'):
        crx.simulate(problem, {}, grid=[0., 1.], method='adaptive')
    with pytest.raises(TypeError): crx.BackwardEuler(newton_iters=True)
    with pytest.raises(ValueError): crx.BackwardEuler(newton_iters=-1)


def test_legacy_entry_points_remain_the_original_functions():
    from circx.mkm.reactors.circx_integrator import solve
    assert crx.solve is solve
    assert callable(crx.pssh) and callable(crx.Mechanism)
