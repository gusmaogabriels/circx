"""Accuracy, balance, rejection and frozen derivatives of the public transport API."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import circx as cx

from scipy.optimize import brentq
from circx.core.integration.transport import _carrier_factor, _smooth_increment, _upwind_increment, stage

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("scheme", ["upwind1", "upwind2", "muscl", "smooth_muscl", "smooth_upwind2"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_open_half_cell_balance_and_replay(dtype, scheme):
    y = np.array([[0.2, 0.1], [0.42, 0.12], [0.0, 0.0], [0.0, 0.0], [0.22, 0.1]], dtype=dtype)
    args = (
        y,
        np.array([0.1, 0.2], dtype),
        dtype(0.4),
        np.array([0.01, 0.1], dtype),
        np.array([2.0, 1.0], dtype),
        dtype(0.7),
    )
    a = cx.adaptive_transport(*args, scheme=scheme)
    assert a.success and a.steps > 1 and jnp.all(a.state >= 0) and jnp.all(a.state @ args[4] < 1.0)
    tol = 1e-6 if dtype == np.float32 else 1e-13
    np.testing.assert_allclose(a.schedule.sum(), 1.0, atol=tol)
    np.testing.assert_allclose(
        np.array([1, 1, 1, 1, 0.5]) @ (a.state - y), a.boundary_transfer, atol=tol
    )
    b = cx.replay_transport(*args, scheme=scheme, schedule=a.schedule)
    assert b.success
    np.testing.assert_allclose(b.state, a.state, atol=tol)


@pytest.mark.gradient
def test_periodic_sine_and_frozen_velocity():
    errors = []
    for n in [32, 64, 128]:
        x = jnp.arange(n) / n
        y = (0.2 + 0.07 * jnp.sin(2 * jnp.pi * x))[:, None]
        args = (y, None, 0.25 * n, jnp.zeros(1), jnp.ones(1))
        result = cx.adaptive_transport(*args)
        assert result.success
        target = 0.2 + 0.07 * jnp.sin(2 * jnp.pi * (x - 0.25))
        errors.append(float(jnp.mean(abs(result.state[:, 0] - target))))
    assert np.log2(errors[-2] / errors[-1]) > 1.9

    def objective(v):
        return cx.replay_transport(
            y, None, v * 0.25 * n, args[3], args[4], schedule=result.schedule
        ).state[n // 4, 0]

    derivative = jax.jit(jax.grad(objective))(1.0)
    fd = (objective(1.0 + 1.0e-5) - objective(1.0 - 1.0e-5)) / 2.0e-5
    np.testing.assert_allclose(derivative, fd, atol=1e-8)
    np.testing.assert_allclose(derivative, -0.07 * 2 * np.pi * 0.25, atol=0.001)
    assert jnp.isnan(objective(1.5))


@pytest.mark.parametrize("scheme", ["muscl", "smooth_muscl", "smooth_upwind2"])
def test_muscl_sharp_front(scheme):
    n = 128
    y = 0.25 * (np.arange(n)[:, None] < n // 4)
    res = cx.adaptive_transport(y, None, n / 4, jnp.zeros(1), jnp.ones(1), scheme=scheme)
    assert res.success and res.state.min() >= 0 and res.state.max() <= 0.25 + 1.0e-12
    np.testing.assert_allclose(res.state.sum(), y.sum(), atol=1.0e-12)
    assert jnp.mean(abs(res.state - np.roll(y, n // 4, axis=0))) < 0.009


def test_budget_failure_invalid_schedule_and_inputs():
    args = (jnp.full((4, 1), 0.1), None, 2.0, jnp.zeros(1), jnp.ones(1))
    run = cx.adaptive_transport(*args, budget=1)
    assert not run.success and jnp.isnan(run.state).all()
    for bad in [run.schedule, [0.5, 0.5], [0.5, 0.0, 0.5], [1.0, -1.0, 1.0], [np.nan]]:
        out = cx.replay_transport(*args, schedule=bad)
        assert not out.success and jnp.isnan(out.state).all()
    assert not cx.adaptive_transport(*args, max_fraction=0.0).success
    assert not cx.adaptive_transport(-args[0], *args[1:]).success
    with pytest.raises(ValueError):
        cx.adaptive_transport(*args, scheme="unknown")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_long_schedule_roundoff_and_hard_budget(dtype):
    args = (
        np.full((5, 1), 0.1, dtype),
        np.array([0.1], dtype),
        dtype(0.1),
        np.array([0.01], dtype),
        np.ones(1, dtype),
    )
    count = 640
    plan = cx.adaptive_transport(*args, budget=count, max_fraction=1 / count)
    assert plan.success and int(plan.steps) == count
    assert abs(float(plan.schedule.sum()) - 1) <= 32 * np.finfo(dtype).eps
    assert (plan.schedule <= dtype(1 / count)).all()
    replay = cx.replay_transport(*args, schedule=plan.schedule)
    assert replay.success
    np.testing.assert_allclose(replay.state, args[0], atol=2 * np.finfo(dtype).eps, rtol=0)
    incomplete = cx.adaptive_transport(*args, budget=count - 1, max_fraction=1 / count)
    assert not incomplete.success and np.isnan(incomplete.state).all()


def _reading(p, scheme):
    # One active cell, first-order loss over 1 s with backward Euler.
    # At k=1 the reacted value is 0.25 and the two adjacent slopes tie.
    y = jnp.array([0.0625, 0.125, 0.5 / (1 + jnp.exp(p)), 0.375, 0.32, 0.11])
    return cx.replay_transport(
        y[:, None], None, 0.25, jnp.array([0.015625]), jnp.ones(1),
        scheme=scheme, schedule=jnp.ones(1),
    ).state[2, 0]


def _check_loss(loss, p, h):
    f = jax.jit(loss)
    derivative = jax.jit(jax.grad(loss))
    grad = float(derivative(p))
    hess = float(jax.jit(jax.hessian(loss))(p))
    np.testing.assert_allclose(grad, jax.jacfwd(loss)(p), atol=1e-10, rtol=1e-10)
    for step in (-h, h):
        # One-sided slopes on both sides. A central difference can hide a kink.
        d = (-3*f(p) + 4*f(p + step) - f(p + 2*step))/(2*step)
        dd = (-3*derivative(p) + 4*derivative(p + step) - derivative(p + 2*step))/(2*step)
        np.testing.assert_allclose(d, grad, atol=2e-7, rtol=1e-7)
        np.testing.assert_allclose(dd, hess, atol=2e-6, rtol=1e-7)
    dd_f = (f(p+h) - 2*f(p) + f(p-h)) / h**2
    np.testing.assert_allclose(dd_f, hess, atol=2e-4, rtol=1e-5)


@pytest.mark.parametrize("scheme", ["smooth_muscl", "smooth_upwind2"])
def test_inverse_gradient_curvature_and_rate_recovery(scheme):
    model = jax.jit(lambda p: _reading(p, scheme))
    _check_loss(lambda p: 0.5 * ((model(p) - 0.20)/0.01)**2, 0.0, 1e-5)
    y0 = float(model(0.0))

    def fit(y):
        return np.exp(brentq(lambda p: float(model(p))-y, -0.005, 0.005, xtol=1e-14))

    np.testing.assert_allclose(fit(y0), 1, atol=1e-12, rtol=0)
    for dy in (-1e-7, 1e-7):
        np.testing.assert_allclose((fit(y0+dy)-1)/dy, 1/jax.grad(model)(0.0), rtol=3e-6)
    # Control on exactly the same stencil and data.
    nonsmooth = jax.jit(lambda p: _reading(p, "muscl"))
    gap = (nonsmooth(1e-7) - 2*nonsmooth(0.0) + nonsmooth(-1e-7))/1e-7
    assert abs(gap) > 0.005


@pytest.mark.parametrize("increment", [_smooth_increment, _upwind_increment])
def test_switches_have_two_derivatives(increment):
    for b in (-0.1, 0., 0.1):
        fn = lambda a: increment(a, jnp.asarray(b))
        for order in range(3):
            assert float(fn(0.0)) == 0.0
            fn = jax.grad(fn)
    for x in (0.5, 1.5):
        _check_loss(_carrier_factor, x, 1e-5)


def test_active_carrier_constraint_is_conservative_and_smooth():
    # Adjacent cells close to saturation, different diffusivities.
    def run(p):
        y = jnp.array([[0.99, 0.0], [0.0, 0.99], [0.99, 0.0], [0.0, 0.99]])
        fo = jnp.array([0.01, 0.20*jnp.exp(p)])
        return stage(y, None, 0., fo, jnp.ones(2), scheme="smooth_muscl")

    y, ok, _, alpha = run(0.)
    assert ok and jnp.min(alpha) < 0.99 and jnp.max(y.sum(axis=1)) < 1
    np.testing.assert_allclose(y.sum(axis=0), [1.98, 1.98], atol=1e-14, rtol=0)
    _check_loss(lambda p: run(p)[0][0, 0], 0., 1e-5)

def test_smooth_upwind2_preserves_unlimited_ramp_and_bounds():
    a = jnp.array([.025, -.04, .03, .02])
    b = jnp.array([.04, -.06, -.02, 0.])
    np.testing.assert_allclose(_upwind_increment(a, b), [.0125, -.02, 0., 0.])
    u = jnp.geomspace(1e-12, 1., 100)
    inc = _upwind_increment(u[:, None], u)
    assert jnp.all(inc >= 0)
    assert jnp.all(inc <= jnp.minimum(u[:, None], u))


@pytest.mark.gradient
def test_transport_replay_transpose_through_pulse():
    """A nested transport branch used to give a nonzero VJP at zero cotangent."""
    times = np.arange(2001) * .001
    pulse = np.interp(times, [0, .064, .068, .320, .324, 2], [1, 1, 3, 3, 1, 1]) / 16
    feed = jnp.asarray(np.column_stack((pulse, np.zeros_like(pulse))))
    initial = jnp.tile(feed[0], (40, 1))
    coverage = jnp.full((40,), .5)
    v = jnp.asarray(np.random.default_rng(7).normal(size=feed.shape))

    def transport(y, inlet):
        return cx.replay_transport(
            y, inlet, .02, jnp.full((2,), .002), jnp.ones(2), .9375,
            scheme="smooth_muscl", schedule=jnp.ones(1),
        ).state

    def response(q, inlet, y0, theta0):
        # Exact backward Euler adsorption root with finite gas storage.
        a, d = .256 * jnp.exp(q), .016 * jnp.exp(q)

        def step(carry, mid):
            y, theta = carry
            first = transport(y, mid)
            p = first[:, 0] + .02 * theta
            b = 1 + a * (p + .02) + d
            h = theta + a * p
            u = 2 * h / (b + jnp.sqrt(b*b - 4*a*.02*h))
            gas = first.at[:, 0].set(p - .02*u)
            z = transport(gas, mid)
            return (z, u), jnp.stack((z[-1, 0], u[19]))

        return jax.lax.scan(step, (y0, theta0), (inlet[:-1] + inlet[1:]) / 2)[1]

    @jax.jit
    def tangent(q, *data):
        return jax.jvp(lambda x: response(x, *data), (q,), (jnp.ones_like(q),))[1]

    @jax.jit
    def adjoint(q, vec, *data):
        _, back = jax.vjp(lambda x: response(x, *data), q)
        return back(vec)[0]

    args = feed, initial, coverage
    direction = tangent(0., *args)
    assert np.max(np.abs(direction)) > 1.e-3
    assert adjoint(0., jnp.zeros_like(v[1:]), *args) == 0.
    np.testing.assert_allclose(adjoint(0., v[1:], *args), jnp.vdot(direction, v[1:]),
                               rtol=1.e-9, atol=1.e-11)
