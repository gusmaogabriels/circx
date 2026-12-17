"""Independent discrete reference for fitting two rates across full histories."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.core.integration.finite_rate import finite_rate_integrate
from circx.mkm.inverse.ensemble_fit import (
    least_squares_loss,
    least_squares_terms,
    observed_least_squares_terms,
)

jax.config.update("jax_enable_x64", True)

_TIMES = np.array([0., 0.03, 0.11, 0.35, 0.8, 1.6])
_INITIAL = np.array([[1., 0.1], [0.2, 1.], [0.4, 0.5]])
_WEIGHTS = np.array([[2.], [0.7], [1.4]])
_TRUTH = np.log([0.45, 2.6])


def _reference(p):
    # Each decay contributes x0 / prod(1 + h*k) to the measured total.
    hk = np.diff(_TIMES)[:, None] * np.exp(p)
    y = _INITIAL[:, None, :] / np.cumprod(1 + hk, axis=0)
    first = -np.cumsum(hk / (1 + hk), axis=0)
    second = -np.cumsum(hk / (1 + hk)**2, axis=0)
    return y.sum(axis=2), y * first, y * (first**2 + second)


def _cases():
    data, _, _ = _reference(_TRUTH)
    return tuple(map(jnp.asarray, (_INITIAL, data, _WEIGHTS)))


def _residual(p, case):
    initial, data, weight = case
    solved = finite_rate_integrate(
        lambda t, x, q: -jnp.exp(q) * x,
        lambda t, x, q: jnp.all(x >= 0),
        jnp.asarray(_TIMES), initial, p,
        newton_iters=4, root_atol=1e-13, root_rtol=1e-13,
    )
    prediction = solved.states[1:].sum(axis=1)
    return jnp.where(solved.success, weight * (prediction - data), jnp.nan)


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_full_history_curvature(batch_size):
    """An uneven final batch must have the same weights as the other cases."""
    p = np.log([0.85, 1.7])
    total, first, second = _reference(p)
    residual = (_WEIGHTS * (total - _reference(_TRUTH)[0])).ravel()
    jac = (first * _WEIGHTS[:, :, None]).reshape(-1, 2)
    curvature = (second * _WEIGHTS[:, :, None]).reshape(-1, 2)
    correction = np.diag(residual @ curvature)
    assert np.linalg.norm(correction) > 1e-3
    evaluate = jax.jit(lambda q, c: observed_least_squares_terms(
        _residual, q, c, batch_size=batch_size))
    actual = evaluate(jnp.asarray(p), _cases())
    assert actual.valid and actual.n_cases == 3
    for value, expected in (
        (actual.loss, 0.5 * (residual @ residual)),
        (actual.gradient, jac.T @ residual),
        (actual.gauss_newton, jac.T @ jac),
        (actual.residual_curvature, correction),
        (actual.observed_hessian, jac.T @ jac + correction),
    ):
        np.testing.assert_allclose(value, expected, atol=2e-12, rtol=2e-12)


def test_recover_shared_rates_from_independent_data():
    cases = _cases()
    evaluate = jax.jit(lambda p: least_squares_terms(_residual, p, cases, batch_size=2))
    loss = jax.jit(lambda p: least_squares_loss(_residual, p, cases, batch_size=2))
    p = jnp.log(jnp.array([0.7, 1.8]))
    for _ in range(5):
        terms = evaluate(p)
        assert terms.valid and terms.n_cases == 3
        np.testing.assert_allclose(terms.loss, loss(p), atol=1e-14)
        p = p - jnp.linalg.solve(terms.gauss_newton, terms.gradient)
    np.testing.assert_allclose(p, _TRUTH, rtol=0, atol=1e-10)
    assert loss(p) < 1e-20


def test_invalid_last_experiment_rejects_entire_fit():
    initial, data, weights = _cases()
    cases = initial.at[-1, 0].set(-1.), data, weights
    p = jnp.asarray(_TRUTH)
    assert jnp.isnan(least_squares_loss(_residual, p, cases, batch_size=2))
    for evaluate in (least_squares_terms, observed_least_squares_terms):
        terms = evaluate(_residual, p, cases, batch_size=2)
        assert not terms.valid and jnp.isnan(terms.loss)
        assert jnp.isnan(terms.gradient).all()
