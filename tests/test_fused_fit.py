"""Full trajectory and host callback controls for a weighted kinetic fit."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares

from circx.mkm.inverse.fused import _callbacks, compile_residual_jacobian

jax.config.update("jax_enable_x64", True)


def _residual(p, observations, *, h):
    # Closed reversible A <-> B. Both rates and the initial fraction vary.
    a, b = jnp.exp(p[:2])
    def advance(y, _):
        value = (y + a*h) / (1 + h*(a+b))
        return value, value
    _, tail = jax.lax.scan(advance, p[2], None, length=observations.shape[0]-1)
    y = jnp.r_[p[2], tail]
    return ((jnp.stack((1-y, y), axis=1) - observations) * jnp.array([3., 2.])).ravel()


@pytest.mark.gradient
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_full_trajectory_and_derivatives(mode):
    n, h = 41, .037
    p = jnp.array([.2, -.3, .16])
    observed = jnp.tile(jnp.array([.45, .55]), (n, 1))
    pair = compile_residual_jacobian(_residual, mode=mode)
    r, J = pair(p, observed, h=h)

    # Closed form of the discrete system and its two species in clock order.
    a, b = np.exp(np.asarray(p[:2]))
    eq = a/(a+b)
    y = eq + (float(p[2])-eq) * (1+h*(a+b))**(-np.arange(n))
    expected = ((np.column_stack((1-y, y))-observed) * np.array([3., 2.])).ravel()
    np.testing.assert_allclose(r, expected, atol=2e-14, rtol=0)
    np.testing.assert_allclose(J.reshape(n, 2, 3).transpose(0, 2, 1) @ np.array([1/3, 1/2]),
                               0., atol=2e-14, rtol=0)
    def original(q):
        return _residual(q, observed, h=h)
    u, v = jnp.array([.3, -.2, .1]), jnp.cos(jnp.arange(r.size))
    np.testing.assert_allclose(J, jax.jacfwd(original)(p), atol=2e-14, rtol=0)
    np.testing.assert_allclose(J @ u, jax.jvp(original, (p,), (u,))[1], atol=2e-14)
    np.testing.assert_allclose(v @ J, jax.vjp(original, p)[1](v)[0], atol=2e-14)
    fd = (original(p+1e-5*u)-original(p-1e-5*u))/2e-5
    np.testing.assert_allclose(J @ u, fd, atol=2e-10, rtol=0)
    batched = jax.jit(jax.vmap(lambda q: pair(q, observed, h=h)))
    np.testing.assert_allclose(batched(jnp.stack((p, p+u)))[0][1], original(p+u), atol=2e-14)


def test_separate_callbacks_bounded_refit():
    h = .07
    truth = np.array([.2, -.3, .16])
    target = _residual(truth, jnp.zeros((31, 2)), h=h).reshape(-1, 2)/jnp.array([3., 2.])
    pair = compile_residual_jacobian(_residual)
    fun, jac = pair.bind(target, h=h)
    result = least_squares(fun, [0., 0., .3], jac=jac, bounds=([-1., -1., 0.], [1., 1., 1.]),
                           loss="soft_l1", gtol=1e-12, ftol=1e-12, xtol=1e-12)
    assert result.success
    np.testing.assert_allclose(result.x, truth, atol=1e-7, rtol=0)


def test_binding_snapshots_and_no_aliasing():
    def model(p, data, *, bounds):
        lo, hi = bounds
        return (lo+(hi-lo)*p)*data["weight"] - data["obs"]
    pair = compile_residual_jacobian(model)
    data = dict(weight=np.array([3.]), obs=np.array([1.]))
    bounds = (np.array([1.]), np.array([5.]))
    fun, jac = pair.bind(data, bounds=bounds)
    data["weight"][:] = 2.
    data["obs"][:] = -4.
    bounds[1][:] = 9.
    other_fun, other_jac = pair.bind(data, bounds=bounds)
    p = np.array([.25])
    jac(p)[:] = 99.
    fun(p)[:] = -3.
    np.testing.assert_array_equal(other_fun(p), [10.])
    np.testing.assert_array_equal(other_jac(p), [[16.]])
    np.testing.assert_array_equal(fun(p), [5.])
    np.testing.assert_array_equal(jac(p), [[12.]])
    p[:] = .5
    np.testing.assert_array_equal(fun(p), [8.])
    np.testing.assert_array_equal(other_fun(p), [14.])


def test_exact_key_and_failed_evaluation():
    calls = []
    def evaluate(p):
        calls.append(p.copy())
        if p[0] == 2.:
            raise ValueError("failed trial")
        return p, np.array([[np.nan if p[0] == 3. else 1.]], dtype=p.dtype)
    fun, jac = _callbacks(evaluate)
    p = np.array([0.])
    jac(p)
    fun(p.copy())
    assert len(calls) == 1
    p[0] = -0.
    assert np.signbit(fun(p)[0])
    p[0] = 1.
    jac(p)
    p[0] = np.nextafter(1., 2.)
    assert fun(p)[0] > 1.
    fun(p.astype(np.float32))
    assert len(calls) == 5
    with pytest.raises(ValueError, match="failed trial"):
        jac([2.])
    fun(p.astype(np.float32))
    assert len(calls) == 7
    assert np.isnan(jac([3.])[0, 0])
    assert np.isnan(jac([3.])[0, 0])
    fun(p.astype(np.float32))
    assert len(calls) == 10


def test_shared_binding_isolated_across_threads():
    calls, barrier = [], Barrier(2, timeout=10)
    def evaluate(p):
        calls.append(p.copy())
        return p**2, np.diag(2*p)
    fun, jac = _callbacks(evaluate)
    def check(z):
        r = fun([z])
        barrier.wait()
        return r[0], jac([z])[0, 0]
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(check, (2., 3.))) == [(4., 4.), (9., 6.)]
    assert len(calls) == 2


def test_validation_and_invalid_trajectory():
    with pytest.raises(ValueError, match="mode"):
        compile_residual_jacobian(jnp.sin, mode="auto")
    with pytest.raises(TypeError, match="callable"):
        compile_residual_jacobian(None)
    for fn in (lambda p: p[0], lambda p: p.astype(int), lambda p: p[:0]):
        with pytest.raises(ValueError, match="residual"):
            compile_residual_jacobian(fn)(jnp.ones(1))
    pair = compile_residual_jacobian(jnp.sqrt)
    fun, jac = pair.bind()
    for p in (jnp.ones(1, int), jnp.ones((1, 1)), jnp.zeros(0)):
        with pytest.raises(ValueError, match="parameters"):
            pair(p)
        with pytest.raises(ValueError, match="parameters"):
            fun(p)
    assert np.isnan(fun([-1.])[0])
    assert not np.isfinite(jac([0.])[0, 0])
    np.testing.assert_array_equal(jac([4.]), [[.25]])
