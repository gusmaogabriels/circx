"""Regression tests for independent gas transport with a weighted carrier."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx
from circx.core.integration.transport import stage

jax.config.update("jax_enable_x64", True)


@pytest.mark.gradient
@pytest.mark.parametrize("dtype,tiny,tol", [
    (jnp.float64, 1.e-180, 1.e-13), (jnp.float32, 1.e-25, 3.e-7),
])
def test_inert_trace_does_not_limit_an_independent_gas(dtype, tiny, tol):
    # Fixed velocity, zero dispersion and spare carrier. In gas 2 the
    # two centred RK stages give y_1 = 1/16 + Co**2 / 32 at the first cell.
    y = jnp.array([[0., 1/16], [0., 1/8], [0., 1/16], [0., 3/32]], dtype)
    weights = jnp.array([2., 1.], dtype)

    def run(s):
        inlet = jnp.stack((s/8, jnp.asarray(1/8, dtype)))

        def f(q):
            result = cx.replay_transport(
                y, inlet, jnp.exp(q)/8, jnp.zeros(2, dtype), weights,
                schedule=jnp.array([1., 0.], dtype), scheme="upwind2",
            )
            return result.state[0, 1], result

        q = jnp.zeros((), dtype)
        value, gradient, state = jax.jvp(f, (q,), (jnp.ones_like(q),), has_aux=True)
        _, pull, _ = jax.vjp(f, q, has_aux=True)
        return value, gradient, pull(jnp.ones_like(q))[0], pull(q)[0], state

    inputs = jnp.array([0., 1., 1.e-6, tiny], dtype)
    out, forward, reverse, zero, result = jax.jit(jax.vmap(run))(inputs)
    assert result.success.all() and (result.state >= 0).all()
    assert (result.state @ weights < 1.).all()
    assert (result.state[1:, 0, 0] > 0).all()
    np.testing.assert_allclose(out, 129/2048, rtol=0., atol=tol)
    np.testing.assert_allclose(forward, 1/1024, rtol=0., atol=tol)
    np.testing.assert_allclose(reverse, 1/1024, rtol=0., atol=tol)
    np.testing.assert_array_equal(zero, jnp.zeros_like(zero))


@pytest.mark.conservation
@pytest.mark.parametrize("scheme", ["upwind1", "upwind2", "muscl"])
@pytest.mark.parametrize("open_end", [False, True])
def test_weighted_carrier_limits_differential_dispersion(scheme, open_end):
    # A componentwise high-order correction alone would exceed the
    # available carrier. Both stages need a shared carrier budget.
    y = jnp.array([[.495, 0.], [0., .99]] * 4)
    inlet = y[-1] if open_end else None
    weights = jnp.array([2., 1.])
    fo = jnp.array([.01, .20])
    vol = jnp.ones(len(y)).at[-1].set(.5 if open_end else 1.)
    z, valid, faces, cap = stage(y, inlet, 0., fo, weights, scheme=scheme)
    assert valid and cap.min() < .1 and z.min() >= 0 and (z @ weights).max() < 1.
    net = (faces[0] - faces[-1]) if open_end else jnp.zeros(2)
    np.testing.assert_allclose(vol @ (z-y), net, atol=1.e-14, rtol=0.)
    out = cx.replay_transport(y, inlet, 0., fo, weights, schedule=jnp.ones(1), scheme=scheme)
    assert out.success and out.state.min() >= 0 and (out.state @ weights).max() < 1.
    np.testing.assert_allclose(vol @ (out.state-y), out.boundary_transfer, atol=1.e-14, rtol=0.)
    bad = cx.replay_transport(y.at[0, 0].set(.5), inlet, 0., fo, weights,
                              schedule=jnp.ones(1), scheme=scheme)
    assert not bad.success and jnp.isnan(bad.state).all()


@pytest.mark.conservation
@pytest.mark.parametrize("feed", [None, 1.])
@pytest.mark.parametrize("trace", [0., 2.**-22])
def test_clean_feed_cannot_gain_mass_through_exit(feed, trace):
    # A repeated negative flux cancels in the half-cell and still adds
    # mass to the bed. Check each boundary on both stages independently.
    y = jnp.array([[0.], [1/8], [trace], [0.]])
    args = (jnp.zeros(1), 1/8, jnp.zeros(1), jnp.ones(1), feed)
    a, ok1, f, _ = stage(y, *args)
    b, ok2, g, _ = stage(a, *args)
    result = cx.replay_transport(y, *args, schedule=jnp.ones(1))
    assert ok1 and ok2 and result.success
    for flux in (f, g):
        assert flux[0, 0] == 0 and flux[-1, 0] >= 0
        np.testing.assert_array_equal(flux[-2], flux[-1])
    net = -.5 * (f[-1] + g[-1])
    assert net[0] <= 0
    np.testing.assert_allclose(result.state, .5 * (y+b), atol=2e-16)
    np.testing.assert_allclose(result.boundary_transfer, net, atol=2e-16)
    np.testing.assert_allclose(np.array([1., 1., 1., .5]) @ (result.state-y), net, atol=2e-16)


@pytest.mark.gradient
def test_zero_feed_has_zero_interior_tangent_at_centred_tie():
    def incoming(x):
        y = jnp.stack((x, 3/8, 0., 0.))[:, None]
        _, _, flux, _ = stage(y, jnp.zeros(1), 1/8, jnp.zeros(1), jnp.ones(1))
        return flux[0, 0]

    assert incoming(1/4) == incoming(1/8) == incoming(1/16) == 0
    assert jax.jvp(incoming, (1/8,), (1.,))[1] == jax.grad(incoming)(1/8) == 0


@pytest.mark.conservation
def test_shortest_open_grid_admits_pulse_without_exit_backflow():
    y = jnp.zeros((2, 1))
    # One interior cell and one mirrored half-cell. Initially the
    # interior must receive the complete donor flux from the inlet.
    z, ok, flux, _ = stage(y, jnp.array([.25]), .125, jnp.zeros(1), jnp.ones(1))
    assert ok
    np.testing.assert_array_equal(z[:, 0], [1/32, 0.])
    np.testing.assert_array_equal(flux[:, 0], [1/32, 0., 0.])
