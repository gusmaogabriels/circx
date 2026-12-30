"""Reject an inadmissible collocation state even when the endpoint is positive."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.mkm.reactors.qb_ode import build_integrator


def decay(q, mode, loop, *, slots=32, check=True, sampled=True,
          diagnostics=False, reverse=False):
    # For z=6 the second Radau IIA stage of y'=-6y is negative.
    # Both the Radau endpoint and the extrapolated endpoint are positive.
    f = lambda y: -6. * y
    solver = build_integrator(
        f, jax.jacfwd(f), 1, method="radau3", mode=mode, doubling_loop=loop,
        controller_ad="frozen", stage_ad="implicit", newton_iters=5,
        saveat=np.array([0., 1.]) if sampled else None, newton_diagnostics=diagnostics,
        max_steps=slots, rtol=1., atol=1., trajectory_ad="discrete_vjp" if reverse else "forward",
        admissible=(lambda t, y: jnp.all(y >= 0)) if check else (lambda t, y: jnp.bool_(True)),
    )
    return solver(jnp.array([q]), 0., 1., 1.)


@pytest.mark.parametrize("mode,loop", [
    ("doubling", "unrolled"), ("doubling", "scan"), ("embedded_radau", "unrolled")
])
def test_reject_hidden_negative_and_retry(mode, loop):
    # Independent tableau solve, no reliance on a solver diagnostic.
    d = np.sqrt(6.)
    A = np.array([[(88-7*d)/360, (296-169*d)/1800, (-2+3*d)/225],
                  [(296+169*d)/1800, (88+7*d)/360, (-2-3*d)/225],
                  [(16-d)/36, (16+d)/36, 1/9]])
    y = np.linalg.solve(np.eye(3) + 6*A, np.ones(3))
    assert y[1] < -.02 and y[2] > 0.
    raw = decay(1., mode, loop, check=False)
    assert raw["finished"] and raw["n_accepted"] == 1 and raw["ys"][-1, 0] > 0.
    a = decay(1., mode, loop)
    assert a["finished"] and a["n_rejected"] >= 1 and a["n_accepted"] > 1
    assert a["n_saved"] == 2 and a["ys"][0, 0] == 1. and a["y_final"][0] > 0.
    b = decay(1., mode, loop, sampled=False, diagnostics=True)
    assert b["finished"] and b["n_rejected"] >= 1
    np.testing.assert_allclose(a["y_final"], b["y_final"], atol=1.e-13)
    failed = decay(1., mode, loop, slots=2)
    assert not failed["finished"] and failed["n_saved"] == 1
    assert np.isnan(failed["ys"][1]).all()


@pytest.mark.parametrize("mode,loop", [
    ("doubling", "scan"), ("embedded_radau", "unrolled")
])
def test_retried_amplitude_and_reverse(mode, loop):
    def output(q, reverse=False):
        return decay(q, mode, loop, reverse=reverse)["ys"][-1, 0]
    primal, tangent = jax.jvp(output, (1.,), (1.,))
    reverse = jax.grad(lambda q: output(q, True))(1.)
    np.testing.assert_allclose([tangent, reverse], primal, rtol=1.e-11)


@pytest.mark.parametrize("mode", ["doubling", "embedded_radau"])
def test_faded_decay_still_rejects_wrong_sign(mode):
    # A normal starting amplitude, but the negative second stage is
    # subnormal. Repeat at an ordinary amplitude to catch a lost sign.
    def rate(y):
        return -1000.0 * y

    solve = build_integrator(
        rate, jax.jacfwd(rate), 1, method="radau3", mode=mode,
        controller_ad="frozen", stage_ad="implicit", newton_iters=8,
        saveat=np.array([0., .006]), max_steps=100, rtol=1., atol=1.,
        admissible=lambda t, y: jnp.all(y >= 0),
    )
    for amplitude in (1., 1.e-307):
        out = solve(jnp.array([amplitude]), 0., .006, .006)
        assert out["finished"] and out["n_rejected"] >= 1
        assert jnp.all(out["ys"] >= 0)


def test_predicate_sees_live_stage_time():
    # For y'=1 the state equals the clock. The time-dependent lower bound
    # is violated in the interior. Neither endpoint exposes the failure.
    def rate(y):
        return jnp.ones_like(y)

    solve = build_integrator(
        rate, jax.jacfwd(rate), 1, method="radau3", mode="embedded_radau",
        controller_ad="frozen", stage_ad="implicit", newton_iters=4,
        max_steps=8, rtol=1., atol=1., saveat=np.array([0., 1.]),
        admissible=lambda t, y: y[0] >= t + t * (1. - t) - 1.e-12,
    )
    out = solve(jnp.array([0.]), 0., 1., 1.)
    assert not out["finished"]
    assert out["n_rejected"] > 0 and out["n_saved"] == 1
    assert np.isnan(out["ys"][-1]).all()


def test_default_retries_hidden_stage_with_a_signed_companion():
    # Only the first component must stay nonnegative. The next two must
    # cross zero together, even though the third derivative starts at zero.
    def field(x):
        return jnp.array([-6. * x[0], -1., x[1]])

    solve = build_integrator(field, jax.jacfwd(field), 3, method="radau3",
                             rtol=1., atol=1., saveat=np.array([0., .5, 1.]))
    out = solve(jnp.array([1., 0., 0.]), 0., 1., 1.)
    assert out["finished"] and out["n_rejected"] >= 1
    assert jnp.all(out["ys"][:, 0] >= 0)
    np.testing.assert_allclose(out["ys"][:, 1:], [[0., 0.], [-.5, -.125], [-1., -.5]],
                               atol=1.e-12)


def test_default_signed_oscillator_and_sensitivity():
    def field(x):
        return jnp.array([x[1], -x[0]])

    t = np.linspace(0., 7., 29)
    solve = build_integrator(field, jax.jacfwd(field), 2, method="radau3",
                             rtol=1.e-9, atol=1.e-11, saveat=t)

    def states(amplitude):
        return solve(jnp.array([amplitude, 0.]), 0., 7., .1)["ys"]

    y, dy = jax.jvp(states, (1.,), (1.,))
    ref = np.stack([np.cos(t), -np.sin(t)], axis=1)
    np.testing.assert_allclose(y, ref, atol=1.e-7, rtol=0)
    np.testing.assert_allclose(dy, ref, atol=1.e-7, rtol=0)


@pytest.mark.parametrize("duration", [1., 1.e-3])
def test_default_nonnegative_transfer(duration):
    def field(x):
        a = 800. * x[0]
        b = 2. * x[1]
        return jnp.stack([-a, a-b, b]) / duration

    t = np.r_[0., np.geomspace(1.e-6, 2., 55)]
    solve = build_integrator(field, jax.jacfwd(field), 3, method="radau3",
                             rtol=1.e-6, atol=1.e-9, saveat=t*duration)
    out = solve(jnp.array([1., 0., 0.]), 0., t[-1]*duration, 1.e-5*duration)
    assert out["finished"] and out["n_saved"] == len(t)
    y = np.asarray(out["ys"])
    assert np.all(y >= 0.)
    np.testing.assert_allclose(y.sum(axis=1), 1., atol=1.e-11, rtol=0)
    a = np.exp(-800.*t)
    b = 800./798.*(np.exp(-2.*t)-a)
    np.testing.assert_allclose(y, np.stack([a, b, 1-a-b], axis=1), atol=1.e-6, rtol=1.e-4)


def test_default_nonfinite_initial_is_not_a_solution():
    solve = build_integrator(lambda x: -x, lambda x: -jnp.eye(1), 1)
    out = solve(jnp.array([jnp.inf]), 0., 0., .1)
    assert not out["finished"] and out["n_saved"] == 0
    assert jnp.isnan(out["y_final"]).all()


def test_subnormal_boundary_and_signed_zero():
    from circx.mkm.reactors.qb_ode import _crossing_allowed
    signed = np.array([np.nextafter(0., -1.)])
    test = jax.jit(lambda u: _crossing_allowed(lambda x: -x, jnp.ones_like(u), u, 1.))
    assert not test(signed)
    assert test(np.array([-0.]))
    solve = build_integrator(
        lambda y: -y, lambda y: -jnp.eye(1), 1,
        admissible=lambda t, state: jnp.all(state >= 0), controller_ad="frozen",
    )
    invalid = solve(signed, 0., 0., .1)
    assert not invalid["finished"] and invalid["n_saved"] == 0
    assert solve(np.array([-0.]), 0., 0., .1)["finished"]


def test_resolve_crossing_when_face_source_cancels():
    # In real arithmetic this is -6*x + z**2. A rounded evaluation
    # can point weakly outwards at zero. It cannot justify a large dip.
    def rhs(state):
        x, z = state
        return jnp.stack((-6*x + ((1+z)**2 - (1+2*z)), z*0))

    step = build_integrator(rhs, jax.jacfwd(rhs), 2, method="radau3",
                            mode="embedded_radau", rtol=1., atol=1.)
    out = step(jnp.array([1., 2.**-53]), 0., 1., 1.)
    assert out["finished"] and out["n_rejected"] > 0
    assert jnp.all(out["y_final"] >= 0)


def test_crossing_scale_survives_product_underflow():
    from circx.mkm.reactors.qb_ode import _crossing_allowed

    def check(k, slope):
        return _crossing_allowed(lambda x: -slope * k * jnp.ones_like(x),
                                 jnp.zeros(1), jnp.array([-1.125 * k]), 1./64)

    check = jax.jit(check)
    for unit in [np.finfo(float).tiny, np.finfo(float).tiny * 1024, 1.]:
        assert not check(unit, 8.)
        assert check(unit, 64.)


def test_declared_domain_rejects_cancelled_outward_source():
    # At x=0 the expanded RHS can be strictly negative in binary64.
    # A declared concentration must never follow it outside the domain.
    def rhs(state):
        x, z = state
        return jnp.stack((-6*x + ((1+z)**2 - (1+2*z)), z*0))

    step = build_integrator(rhs, jax.jacfwd(rhs), 2, method="radau3",
                            mode="embedded_radau", rtol=1., atol=1.,
                            max_steps=32, controller_ad="frozen",
                            admissible=lambda t, y: jnp.all(y >= 0))
    out = step(jnp.array([0., 2.**-53]), 0., 1., 1.)
    assert jnp.all(out["y_final"] >= 0)
    assert out["finished"] | (out["n_rejected"] > 0)


def test_no_spurious_source_even_below_newton_tolerance(monkeypatch):
    # Inject a small roundoff-sized slope in a coupled linear solve.
    # With no source an empty population cannot grow.
    from circx.mkm.reactors import qb_ode
    original = qb_ode._stage_linear_solver

    def perturbed(*args, **kwargs):
        factor, solve = original(*args, **kwargs)
        return factor, lambda lu, g: solve(lu, g) - 1.e-30

    monkeypatch.setattr(qb_ode, "_stage_linear_solver", perturbed)
    f = lambda x: -x
    step = build_integrator(f, jax.jacfwd(f), 1, method="radau3",
                            max_steps=4, newton_iters=1)
    out = step(jnp.zeros(1), 0., 1., .1)
    assert not out["finished"]
    assert out["n_accepted"] == 0 and out["n_rejected"] > 0


def test_signed_pulse_cannot_lose_its_entire_update():
    def rhs(state):
        y, z, k = state
        return jnp.stack((-k*(192*(1-z)**2 + 8.), 64.+0*z, 0*k))

    solver = build_integrator(rhs, jax.jacfwd(rhs), 3, method="radau3",
                              mode="embedded_radau", max_steps=16,
                              rtol=1., atol=1.)
    for k in (1., np.finfo(float).tiny):
        result = solver(jnp.array([0., 0., k]), 0., 1./64, 1./64)
        if result["finished"]:
            np.testing.assert_allclose(float(result["y_final"][0])/k, -1.125,
                                       rtol=1.e-12, atol=0.)
        else:
            assert k < 1. and result["n_rejected"] > 0
