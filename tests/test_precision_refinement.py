"""Checks on synthetic kinetics, precision boundaries and bounded fit restarts."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.mkm.refinement import refine_fit
from tests.test_finite_inventory import compile_finite
from tests.test_guarded_rates import adsorption

jax.config.update("jax_enable_x64", True)


def test_switch_at_equilibrium_and_threshold():
    args = adsorption()
    f, _ = compile_finite(*args, rate_precision="adaptive", log_speed_steps=(0,))
    assert f.contract["rate_rtol"] == 1e-10
    k = jnp.array([256., 16., -.5])
    s = 4*jnp.finfo(float).eps/1e-10 * jnp.array([0., .99, 1.01])
    a = (1+s)/(1-s)/16
    mask = jax.jit(jax.vmap(lambda x: f.rate_mask(jnp.array([x, 0.]), jnp.array([.5]), k)))
    np.testing.assert_array_equal(mask(a)[:, 0], [True, True, False])
    for bad in [0., -1., 1., True, np.inf, np.nan]:
        with pytest.raises(ValueError, match="rate_rtol"):
            compile_finite(*args, rate_precision="adaptive", rate_rtol=bad)
    with pytest.raises(ValueError, match="adaptive"):
        compile_finite(*args, rate_rtol=1.e-7)


def test_adaptive_jit_net_and_speed():
    m, bed, grid, ops = adsorption()
    m.adsorbates = ("A*", "B*")
    m.steps = (dict(m.steps[0], gas_reactant=None, reactants={0: 1}, products={1: 1},
                    sites_left=0, rate_sites=0, sites_right=0),)
    f, _ = compile_finite(m, bed, grid, ops, rate_precision="adaptive", log_speed_steps=(0,))
    gas = jnp.zeros(2)
    u = 2.**-27
    theta = jnp.array([1-u, u])

    def net(speed):
        k = jnp.array([1+u, 1/u, speed])
        return f.node.residual(jnp.concatenate((gas, theta)), gas, theta, k, 1., 1., 1.)[2]

    for fn in (net, jax.jacfwd(net), jax.grad(net)):
        assert jax.jit(fn)(0.) == -u*u


def test_muscl_pulse():
    m, bed, grid, ops = adsorption()
    grid.convection = "muscl"
    f, _ = compile_finite(m, bed, grid, ops, rate_precision="adaptive")
    assert f.contract["transport"] == "smooth_muscl"
    gas = jnp.array([[0., 0.], [.3, 0.], [.3, 0.], [0., 0.]])
    c, h, err = f(jnp.array([8., 2.]), gas, jnp.zeros((4, 1)), jnp.zeros((3, 2)))
    assert err < 1e-10 and c.min() >= 0 and h.min() >= 0 and h.max() < 1
    assert c[:, :, 0].max() > 0


def test_refine_check_and_warm_restart():
    # An active upper limit is a stationary point for the constrained problem.
    def first(x):
        return x - 2., jnp.eye(1)

    def second(x):
        return x - .75, jnp.eye(1)

    def fail(_):
        pytest.fail("unnecessary restart")

    good = refine_fit([1.], first, first, fail, upper=1.)
    assert good.accepted and not good.restarted and good.initial.projected_gradient == 0
    trial = refine_fit([1.], first, second, None, upper=1.)
    assert not trial.accepted and not trial.restarted

    def resume(x):
        r, J = second(x)
        return x - jnp.linalg.solve(J, r)

    fixed = refine_fit([1.], first, second, resume, upper=1.)
    assert fixed.accepted and fixed.restarted and fixed.x[0] == .75 and fixed.loss == 0
    bad = refine_fit([1.], first, second, lambda x: x, upper=1.)
    assert bad.restarted and not bad.accepted
    with pytest.raises(ValueError, match='infeasible'):
        refine_fit([1.], first, second, lambda x: x+1., upper=1.)


def test_gradients_are_checked_even_when_residuals_match():
    def first(x):
        return x, jnp.eye(1)

    def changed(x):
        return x, 2 * jnp.eye(1)

    assert not refine_fit([0.], first, changed, None).accepted
    invalid = refine_fit([0.], first, lambda x: (x*jnp.nan, jnp.eye(1)), lambda x: x)
    assert not invalid.accepted and not invalid.restarted
    with pytest.raises(ValueError, match='shape'):
        refine_fit([0.], first, lambda x: (x, x), None)


def test_large_coordinate_does_not_hide_interior_gradient():
    # One gradient step rounds back to the starting point in binary64.
    def residual(x):
        return (x - 1.e16) + 1., jnp.eye(1)

    trial = refine_fit([1.e16], residual, residual, None)
    assert trial.initial.projected_gradient == 1.
    assert not trial.accepted
