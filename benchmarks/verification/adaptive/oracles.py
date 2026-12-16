"""Analytic checks for the new public APIs, including derivatives of both extents."""

import jax
import jax.numpy as jnp
import numpy as np
import circx as cx


def exchange():
    # A <-> B in a closed batch. The molar inventory is one. A(0) = 0.7.
    def rates(t, x, p):
        return p * x

    def rhs(t, x, p):
        f, r = rates(t, x, p)
        return jnp.array([r - f, f - r])

    def exact(p, t):
        k, h = p
        q = k + h
        eq = h / q
        a = eq + (0.7 - eq) * np.exp(-q * t)
        area = eq * t + (0.7 - eq) * (-np.expm1(-q * t)) / q
        return np.stack([a, 1 - a, k * area, h * (t - area)], axis=-1)

    batch = cx.ODEProblem(rhs, jnp.array([0.7, 0.3]))
    model = cx.with_integrals(batch, rates, jnp.zeros(2))
    s = np.array([0.5, 0.25, 2.0, 0.1])
    scaled = cx.nondimensionalize(model, time_scale=0.5, state_scales=s)
    p = np.array([4.0, 1.0])
    tangent = np.array([1.0, 0.0])
    plan = cx.simulate_adaptive(
        scaled,
        p,
        grid=np.linspace(0.0, 2.0, 17),
        atol=0.001,
        observe=lambda t, x, p: x * s,
        tangent=tangent,
        max_refinements=11,
    )
    assert plan.success, plan.reason

    def run(k):
        return cx.simulate(scaled, k, grid=plan.grid).states * s

    u = run(p)
    original = cx.simulate(model, p, grid=plan.grid * 0.5)
    assert original.success
    np.testing.assert_allclose(u, original.states, rtol=0, atol=2e-11)
    np.testing.assert_allclose(u[:, 0] + u[:, 1], 1.0, atol=2e-11, rtol=0)
    np.testing.assert_allclose(u[:, 1] - 0.3, u[:, 2] - u[:, 3], atol=2e-11, rtol=0)
    jac = jax.jacfwd(run)(p)
    reverse = jax.jacrev(lambda k: run(k)[-1])(p)
    np.testing.assert_allclose(reverse, jac[-1], rtol=1e-9, atol=1e-10)
    t = plan.grid * 0.5
    ref = np.stack([exact(p + 1j * 1e-24 * v, t).imag / 1e-24 for v in np.eye(2)], axis=-1)
    e1 = np.max(abs(np.asarray(u) - exact(p, t)))
    e2 = np.max(abs(np.asarray(jac) - ref))
    print(
        "reversible exchange",
        len(t) - 1,
        "steps, max errors in states and extents",
        e1,
        "and derivatives",
        e2,
    )
    assert max(e1, e2) < 0.001


def wave(scheme):
    # Periodic advection and diffusion of two harmonics, exact solution on [0,1].
    errors = []
    for n in (32, 64, 128, 256):
        x = np.arange(n)[:, None] / n
        w = 2 * np.pi * np.array([1, 2])
        diff = np.array([0.005, 0.002])

        def solution(t):
            return 0.18 + 0.07 * np.sin(w * (x - t)) * np.exp(-(w**2) * diff * t)

        t = 0.125
        args = (solution(0), None, n * t, diff * n * n * t, np.ones(2))
        pilot = cx.adaptive_transport(*args, scheme=scheme, budget=512)
        assert pilot.success
        actual = np.asarray(pilot.state)
        np.testing.assert_allclose(actual.mean(axis=0), 0.18, atol=2e-13, rtol=0)
        replay = cx.replay_transport(*args, scheme=scheme, schedule=pilot.schedule)
        assert replay.success
        np.testing.assert_allclose(actual, replay.state, atol=1e-13, rtol=0)
        errors.append(float(abs(actual - solution(t)).mean()))
    order = np.log2(np.array(errors[:-1]) / errors[1:])
    print(scheme, "mean absolute errors", errors, "orders", order)
    assert np.min(order[-2:]) > {"upwind1": 0.8, "upwind2": 1.85, "muscl": 1.5, "smooth_muscl": 1.8, "smooth_upwind2": 1.8}[scheme]


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    exchange()
    for name in ("upwind1", "upwind2", "muscl", "smooth_muscl", "smooth_upwind2"):
        wave(name)
