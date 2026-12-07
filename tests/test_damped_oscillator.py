"""Non-chemical controls for the existing CIRCX callback path.

Case: signed mechanical displacement/velocity, omega=1.3, gamma=0.2.
Operator: fixed-grid backward Euler with the existing feasible implicit root.
Control: independent 2x2 linear recurrence and its analytical parameter
derivatives, plus continuous underdamped closed form on refined grids.
Falsifier: full-history, either AD direction, signed-state or refinement gate
fails. This does not qualify general constrained mechanics or arbitrary DAEs.
"""
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update('jax_enable_x64', True)
pytestmark = pytest.mark.verification
spec = importlib.util.spec_from_file_location(
    'damped_oscillator_example',
    Path(__file__).resolve().parents[1] / 'examples/damped_oscillator.py')
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)
OPTIONS = dict(newton_iters=4, root_atol=2e-13, root_rtol=2e-13)


def _discrete_oracle(times, initial, omega, gamma):
    matrix = np.array([[0., 1.], [-omega**2, -2*gamma]])
    derivatives = np.array([[[0., 0.], [-2*omega, 0.]],
                            [[0., 0.], [0., -2.]]])
    states, jacobians = [np.array(initial)], [np.zeros((2, 2))]
    for dt in np.diff(times):
        lhs = np.eye(2) - dt*matrix
        state = np.linalg.solve(lhs, states[-1])
        forcing = np.column_stack([d @ state for d in derivatives])
        jac = np.linalg.solve(lhs, jacobians[-1] + dt*forcing)
        states.append(state)
        jacobians.append(jac)
    return np.array(states), np.array(jacobians)


def _continuous(times, initial, omega, gamma):
    wd = np.sqrt(omega**2 - gamma**2)
    a = initial[0]
    b = (initial[1] + gamma*a)/wd
    envelope = np.exp(-gamma*times)
    cosine, sine = np.cos(wd*times), np.sin(wd*times)
    position = envelope*(a*cosine+b*sine)
    velocity = envelope*((-gamma*a+wd*b)*cosine+(-gamma*b-wd*a)*sine)
    return np.stack((position, velocity), axis=-1)


def test_signed_full_history_and_both_parameter_jacobians(record_property):
    times = jnp.array([0., .03, .11, .29, .6, 1.0, 1.8, 2.7, 4.])
    initial = jnp.array([1., -.2])
    params = jnp.array([1.3, .2])

    def solve(p):
        return example.simulate(times, initial,
            {'omega': p[0], 'gamma': p[1]}, **OPTIONS)

    result = jax.jit(solve)(params)
    truth, jacobian = _discrete_oracle(np.asarray(times), np.asarray(initial), *np.asarray(params))
    assert bool(result.success) and np.asarray(result.step_success).all()
    assert np.min(np.asarray(result.states)[:, 0]) < 0
    assert np.min(np.asarray(result.states)[:, 1]) < 0
    np.testing.assert_allclose(result.states, truth, rtol=3e-11, atol=3e-13)
    history = lambda p: solve(p).states
    for name, method in [('forward', jax.jacfwd), ('reverse', jax.jacrev)]:
        actual = jax.jit(method(history))(params)
        np.testing.assert_allclose(actual, jacobian, rtol=3e-9, atol=3e-11)
        record_property(name+'_jacobian_max_abs', float(np.max(np.abs(actual-jacobian))))
    record_property('state_max_abs', float(np.max(np.abs(result.states-truth))))


def test_continuous_whole_history_refinement(record_property):
    initial = jnp.array([1., -.2])
    errors = []
    for count in [41, 81, 161]:
        times = jnp.linspace(0., 4., count)
        result = jax.jit(lambda: example.simulate(times, initial,
            {'omega': jnp.array(1.3), 'gamma': jnp.array(.2)}, **OPTIONS))()
        assert bool(result.success)
        truth = _continuous(np.asarray(times), np.asarray(initial), 1.3, .2)
        errors.append(float(np.max(np.abs(result.states-truth))))
    assert all(a/b > 1.8 for a,b in zip(errors,errors[1:])), errors
    record_property('continuous_history_errors_41_81_161', str(errors))
