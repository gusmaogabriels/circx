"""A localized gas perturbation on the leading edge of a synthetic pulse.

The fixed input is the gas fraction at nodes 101–121 (inlet node 0) at
590 ms from a 160-interval, 1 ms smooth_upwind2 simulation, rounded to
11 decimals. The feed rises from 1/16 to 3/16 over 64–68 ms and returns
over 320–324 ms. The bed has unit transit time, Pe=400, carrier feed
15/16 and reversible adsorption rates 256 and 16 per second with a site
inventory ratio of .02. The initial coverage is .5.

This control isolates transport. Hold the first value as the local inlet
and perturb only original node 111. Use the same initial values and 20
RK2 half-steps for every scheme, with no subsequent chemistry.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx

jax.config.update("jax_enable_x64", True)

FRONT = [
    .11963224452, .10804013819, .09699121407, .08716566236, .07903365136,
    .07277630815, .06830660548, .06534277102, .06375145885, .06298200978,
    .06274360422, .06260850457, .06254841306, .06251824599, .06250936961,
    .06250424992, .06250174639, .06250077773, .06250033103, .06250017408,
    .06250011220,
]


@pytest.mark.gradient
@pytest.mark.parametrize("scheme", ["smooth_upwind2", "smooth_koren", "oweno3", "weno5z"])
def test_front_perturbation(scheme):
    def trajectory(front, amplitude):
        initial = front[1:, None].at[9, 0].add(amplitude)

        def step(y, _):
            r = cx.replay_transport(y, front[:1], .08, jnp.array([.032]), jnp.ones(1),
                                    .9375, scheme=scheme, schedule=jnp.ones(1))
            return r.state, (r.state[:, 0], r.boundary_transfer[0], r.success)

        return jax.lax.scan(step, initial, None, length=20)[1]

    front = jnp.asarray(FRONT)
    solve = jax.jit(trajectory)
    values, tangent = jax.jit(lambda f: jax.jvp(
        lambda a: trajectory(f, a), (0.,), (1.,)))(front)
    y, flow, ok = values
    dy, dflow, _ = tangent
    h = 1.e-8
    plus, _, ok_plus = solve(front, h)
    minus, _, ok_minus = solve(front, -h)
    assert (ok & ok_plus & ok_minus).all()
    np.testing.assert_allclose(dy, (plus-minus)/(2*h), rtol=0., atol=5.e-7)

    # The outlet has half volume. The initial perturbation has unit inventory.
    volume = jnp.ones(y.shape[1]).at[-1].set(.5)
    np.testing.assert_allclose((y-front[1:]) @ volume, jnp.cumsum(flow), atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(dy @ volume, 1+jnp.cumsum(dflow), atol=1.e-12, rtol=0.)

    # This checks growth for one input and direction only. The legacy
    # control is included for derivative and inventory checks.
    if scheme != "smooth_upwind2":
        assert jnp.max(abs(dy)) <= 1.0
        assert jnp.max(abs(dy[-1])) < .5
