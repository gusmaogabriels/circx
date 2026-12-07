"""Small API controls for full finite-rate integration and its batch wrapper.

Case/operator: fixed-grid backward Euler on scalar finite-rate balances, plus
input-contract and zero-duration-history controls. Exact scalar recurrences
and their differentiated equations are independent of the candidate root.
Metrics are complete requested histories, parameter-PyTree derivatives,
per-case refusal and result shapes. A mixed lane contaminating another lane,
an accepted invalid contract, or a wrong derivative falsifies its control.
No PDE accuracy, adaptive equivalence or parallel-speed claim follows.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.core.integration.finite_rate import (
    finite_rate_ensemble,
    finite_rate_integrate,
)

jax.config.update('jax_enable_x64', True)
pytestmark = pytest.mark.verification
OPTIONS = dict(newton_iters=4, root_atol=2e-13, root_rtol=2e-13)


def _admissible(t, state, parameters):
    del t, parameters
    return jnp.all(jnp.isfinite(state)) & jnp.all(state >= 0.)


def _decay(t, state, parameters):
    del t
    return -parameters['rate']*state


def _scalar_decay(times, initial, rate):
    values = [float(initial)]
    for left, right in zip(times, times[1:]):
        values.append(values[-1]/(1. + float(right-left)*float(rate)))
    return np.asarray(values)


@pytest.mark.parametrize('shared_parameters', [False, True])
def test_ensemble_wrapper_parameter_axes_and_complete_histories(shared_parameters):
    times = jnp.asarray([0., .04, .11])
    initial = jnp.asarray([[.2], [.7], [1.1]])
    rates = [1.3, 1.3, 1.3] if shared_parameters else [.4, 1.3, 3.1]
    parameters = {'rate': jnp.asarray(rates[0] if shared_parameters else rates)}
    axes = (None, 0, None) if shared_parameters else (None, 0, 0)
    result = jax.jit(lambda starts, p: finite_rate_ensemble(
        _decay, _admissible, times, starts, p, in_axes=axes, **OPTIONS))(
            initial, parameters)
    scalar = [finite_rate_integrate(
        _decay, _admissible, times, initial[i], {'rate': jnp.asarray(rates[i])},
        **OPTIONS) for i in range(len(rates))]
    expected = np.stack([_scalar_decay(np.asarray(times), y[0], k)
                         for y, k in zip(np.asarray(initial), rates)])
    assert np.asarray(result.success).all()
    np.testing.assert_array_equal(result.step_success, np.ones((3, 2), dtype=bool))
    np.testing.assert_array_equal(result.ts, np.broadcast_to(np.asarray(times), (3, 3)))
    np.testing.assert_allclose(result.states[:, :, 0], expected, rtol=2e-11, atol=2e-13)
    for field in ('states', 'step_success', 'success', 'newton_steps'):
        np.testing.assert_allclose(getattr(result, field),
            np.stack([np.asarray(getattr(row, field)) for row in scalar]),
            rtol=2e-11, atol=2e-13)
    assert np.isfinite(np.asarray(result.residual_norm)).all()
    assert np.all(np.asarray(result.residual_norm) <= 1.)


def test_shared_parameter_ensemble_preserves_valid_lane_when_another_is_invalid():
    times = jnp.asarray([0., .04, .11])
    initial = jnp.asarray([[-.2], [.7]])
    result = jax.jit(lambda starts: finite_rate_ensemble(
        _decay, _admissible, times, starts, {'rate': jnp.asarray(1.3)},
        in_axes=(None, 0, None), **OPTIONS))(initial)
    np.testing.assert_array_equal(result.success, [False, True])
    np.testing.assert_array_equal(result.step_success, [[False, False], [True, True]])
    assert np.isnan(np.asarray(result.states[0])).all()
    np.testing.assert_allclose(result.states[1, :, 0],
        _scalar_decay(np.asarray(times), .7, 1.3), rtol=2e-11, atol=2e-13)


def test_nested_parameter_pytree_jacobian_jvp_and_pullback_match_exact_recurrence():
    times = jnp.asarray([0., .04, .11])
    p = {'kinetics': {'rate': jnp.asarray(1.3)},
         'forcing': (jnp.asarray(.2), jnp.asarray(.7))}

    def rhs(t, state, parameters):
        constant, slope = parameters['forcing']
        return constant + slope*t - parameters['kinetics']['rate']*state

    def history(parameters):
        return finite_rate_integrate(rhs, _admissible, times,
            jnp.asarray([.6]), parameters, **OPTIONS).states[:, 0]

    # Differentiate y_new=(y_old+h*(constant+slope*t_new))/(1+h*rate)
    # as ordinary scalar arithmetic, without differentiating candidate code.
    values, derivative_rows = [.6], [[0., 0., 0.]]
    rate, constant, slope = 1.3, .2, .7
    for left, right in zip(np.asarray(times), np.asarray(times)[1:]):
        h = float(right-left)
        denominator = 1. + h*rate
        value = (values[-1]+h*(constant+slope*float(right)))/denominator
        previous = derivative_rows[-1]
        derivative_rows.append([(previous[0]-h*value)/denominator,
                                (previous[1]+h)/denominator,
                                (previous[2]+h*float(right))/denominator])
        values.append(value)
    exact = np.asarray(derivative_rows)
    actual = jax.jit(jax.jacfwd(history))(p)
    matrix = np.column_stack((actual['kinetics']['rate'], *actual['forcing']))
    np.testing.assert_allclose(history(p), values, rtol=2e-11, atol=2e-13)
    np.testing.assert_allclose(matrix, exact, rtol=2e-10, atol=2e-12)
    direction = {'kinetics': {'rate': jnp.asarray(.3)},
                 'forcing': (jnp.asarray(-.4), jnp.asarray(.2))}
    _, tangent = jax.jit(lambda args, seed: jax.jvp(history, (args,), (seed,)))(p, direction)
    np.testing.assert_allclose(tangent, exact @ np.asarray([.3, -.4, .2]),
                               rtol=2e-10, atol=2e-12)
    weights = jnp.asarray([.2, -.3, .8])
    reverse = jax.jit(jax.grad(lambda args: jnp.vdot(weights, history(args))))(p)
    reverse_vector = np.asarray([reverse['kinetics']['rate'], *reverse['forcing']])
    np.testing.assert_allclose(reverse_vector, np.asarray(weights) @ exact,
                               rtol=2e-10, atol=2e-12)


@pytest.mark.parametrize('case,error', [
    ('integer_state', TypeError), ('complex_state', TypeError),
    ('matrix_state', ValueError), ('empty_state', ValueError),
    ('matrix_times', ValueError), ('empty_times', ValueError),
    ('scale_shape', ValueError),
])
def test_static_state_time_and_scale_contracts_refuse_invalid_inputs(case, error):
    times, initial = jnp.asarray([0., .1]), jnp.asarray([.6])
    options = dict(OPTIONS)
    if case == 'integer_state':
        initial = jnp.asarray([1], dtype=jnp.int32)
    elif case == 'complex_state':
        initial = jnp.asarray([.6 + 0.j])
    elif case == 'matrix_state':
        initial = initial[None, :]
    elif case == 'empty_state':
        initial = jnp.asarray([], dtype=jnp.float64)
    elif case == 'matrix_times':
        times = times[None, :]
    elif case == 'empty_times':
        times = jnp.asarray([], dtype=jnp.float64)
    else:
        options['root_atol'] = jnp.asarray([1e-12, 1e-12])
    with pytest.raises(error):
        finite_rate_integrate(_decay, _admissible, times, initial,
                              {'rate': jnp.asarray(1.3)}, **options)


@pytest.mark.parametrize('budget', [-1, True, 1.5, 2**31])
def test_invalid_static_newton_budgets_are_refused(budget):
    with pytest.raises(ValueError):
        finite_rate_integrate(_decay, _admissible, jnp.asarray([0., .1]),
            jnp.asarray([.6]), {'rate': jnp.asarray(1.3)},
            **dict(OPTIONS, newton_iters=budget))


@pytest.mark.parametrize('atol,rtol', [
    (-1e-12, 1e-10), (1e-10, -1e-12), (0., 0.),
    (float('nan'), 1e-10), (1e-10, float('inf')),
])
def test_invalid_residual_scales_refuse_without_attempting_steps(atol, rtol):
    result = finite_rate_integrate(_decay, _admissible,
        jnp.asarray([0., .1]), jnp.asarray([.6]), {'rate': jnp.asarray(1.3)},
        **dict(OPTIONS, root_atol=atol, root_rtol=rtol))
    assert not bool(result.success)
    np.testing.assert_array_equal(result.step_success, [False])
    np.testing.assert_array_equal(result.newton_steps, [0.])
    assert np.isnan(np.asarray(result.states)).all()


@pytest.mark.parametrize('case', ['rhs_shape', 'rhs_dtype', 'predicate_shape', 'predicate_dtype'])
def test_callback_shape_and_dtype_contracts_are_explicit(case):
    rhs, predicate = _decay, _admissible
    if case == 'rhs_shape':
        rhs = lambda t, y, p: jnp.concatenate((y, y))
    elif case == 'rhs_dtype':
        rhs = lambda t, y, p: (-p['rate']*y).astype(jnp.float32)
    elif case == 'predicate_shape':
        predicate = lambda t, y, p: y >= 0.
    else:
        predicate = lambda t, y, p: jnp.asarray(1., dtype=y.dtype)
    with pytest.raises(TypeError):
        finite_rate_integrate(rhs, predicate, jnp.asarray([0., .1]),
            jnp.asarray([.6]), {'rate': jnp.asarray(1.3)}, **OPTIONS)


def test_single_time_returns_initial_state_empty_diagnostics_and_identity_derivative():
    times, initial = jnp.asarray([.4]), jnp.asarray([.6, .2])

    def solve(y):
        return finite_rate_integrate(_decay, _admissible, times, y,
            {'rate': jnp.asarray(1.3)}, **OPTIONS)

    result = jax.jit(solve)(initial)
    assert bool(result.success)
    np.testing.assert_array_equal(result.states, np.asarray(initial)[None, :])
    for field in ('step_success', 'residual_norm', 'newton_steps'):
        assert getattr(result, field).shape == (0,)
    np.testing.assert_array_equal(jax.jit(jax.jacfwd(lambda y: solve(y).states[0]))(initial),
                                  np.eye(2))
    derivative = jax.grad(lambda rate: finite_rate_integrate(_decay, _admissible,
        times, initial, {'rate': rate}, **OPTIONS).states[0].sum())(jnp.asarray(1.3))
    np.testing.assert_array_equal(derivative, 0.)


@pytest.mark.parametrize('invalid_time', [False, True])
def test_single_time_failure_is_not_vacuously_successful_and_parameter_ad_is_invalid(invalid_time):
    times = jnp.asarray([float('nan') if invalid_time else .4])
    initial = jnp.asarray([.6 if invalid_time else -.2])

    def solve(rate):
        return finite_rate_integrate(_decay, _admissible, times, initial,
                                    {'rate': rate}, **OPTIONS)

    result = jax.jit(solve)(jnp.asarray(1.3))
    assert not bool(result.success)
    assert result.step_success.shape == (0,)
    assert np.isnan(np.asarray(result.states)).all()
    observable = lambda rate: solve(rate).states[0, 0]
    assert np.isnan(np.asarray(jax.jit(jax.jacfwd(observable))(jnp.asarray(1.3)))).all()
    assert np.isnan(np.asarray(jax.jit(jax.grad(observable))(jnp.asarray(1.3)))).all()
