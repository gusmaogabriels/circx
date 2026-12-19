"""Independent synthetic oracles for finite mass action under XLA."""
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.mkm.reactors._guarded_rates import compile_guarded_rates
from circx.mkm.reactors.tcat_declared import compile_axial_integrator
from tests import _tcat_declared_fixture as f
from tests.test_finite_inventory import compile_finite, five_steps

jax.config.update("jax_enable_x64", True)


def adsorption():
    m, bed, grid, ops = f.configuration()
    ops["dispersion"] = f.DISPERSION
    m.steps = (dict(m.steps[0], forward_index=0, reverse_index=1,
                    equilibrium_index=None, constraint=None),)
    m.equilibrated_steps = ()
    return m, bed, grid, ops


def test_cancellation_and_shared_log_speed():
    m, bed, grid, ops = adsorption()
    m.adsorbates = ("A*", "B*")
    m.steps = (dict(m.steps[0], gas_reactant=None, reactants={0: 1}, products={1: 1},
                    sites_left=0, rate_sites=0, sites_right=0),)
    solve, _ = compile_finite(m, bed, grid, ops, rate_precision="guarded", log_speed_steps=(0,))
    assert solve.contract["log_speed_steps"] == (0,)
    # (1+a)(1-a) - (1/a)a is invisible to a rounded product.
    a = 2.**-27
    theta = jnp.array([1-a, a])
    gas = jnp.zeros(2)

    def net(z):
        k = jnp.stack((1+a, 1/a, z))
        return solve.node.residual(jnp.concatenate((gas, theta)), gas, theta, k, 1., 1., 1.)[2]

    shifts = jnp.array([0., -1., .25])
    for fn in (net, jax.jacfwd(net), jax.grad(net)):
        values = jax.jit(jax.vmap(fn))(shifts)
        np.testing.assert_allclose(values, -a*a*np.exp(shifts), rtol=4e-16, atol=0.)


def test_mass_action_exact_input_oracle():
    m, *_ = five_steps()
    fn = compile_guarded_rates(m.steps, dict(zip(m.gas, range(3))), len(m.adsorbates))
    # Synthetic near-equilibrium points, including an exact zero.
    a = 2.**-27
    t = jnp.array([[0., .5, .25, 0.], [a, .5, .25-a, 0.],
                   [.125, .5, .125+a, .125], [.0625, .125, .25, .0625]])
    k = jnp.ones(10).at[5].set(2.)
    y = jnp.array([.25, .5, 0.])
    expected = []
    for state in np.asarray(t):
        x = list(map(Fraction, state))
        expected.append(float(x[1]*(1-sum(x))-2*x[2]**2))
    actual = jax.jit(jax.vmap(lambda x: fn(x, y, k)))(t)[:, 2]
    np.testing.assert_array_equal(actual, expected)
    # At equilibrium the net vanishes but d/dk_forward is live.
    assert jax.jit(jax.grad(lambda v: fn(t[0], y, v)[2]))(k)[4] == .125
    with pytest.raises(TypeError, match="float64"):
        fn(t[0], y, k.astype(jnp.float32))


def test_zero_and_irreversible_derivatives():
    m, *_ = adsorption()
    forward = dict(m.steps[0], reverse_index=None, reversible=False)
    fn = compile_guarded_rates([forward], {"A": 0, "B": 1}, 1)

    def net(x):
        rate, gas, theta = x
        return fn(theta[None], jnp.array([gas, 0.]), rate[None])[0]

    points = jnp.array([[2., 0., 0.], [0., .5, 0.], [2., .5, 1.]])
    np.testing.assert_array_equal(jax.jit(jax.vmap(net))(points), 0.)
    for diff in (jax.jacrev, jax.jacfwd):
        np.testing.assert_array_equal(jax.jit(jax.vmap(diff(net)))(points),
                                      [[0., 2., 0.], [.5, 0., 0.], [0., 0., -1.]])


@pytest.mark.parametrize("mode", ["guarded", "adaptive"])
def test_guarded_inventory_gradient(mode):
    fixture = adsorption()
    solve, _ = compile_finite(*fixture, rate_precision=mode, log_speed_steps=(0,))
    standard, _ = compile_finite(*fixture)
    feed = jnp.array(f.INLET)
    theta, gas = jnp.array(f.OCCUPIED), jnp.array(f.INITIAL_GAS)
    k = jnp.array([8., 2.])

    def fields(z):
        return solve(jnp.append(k, z), feed, theta, gas)

    def observe(z):
        return fields(z)[0][-1, -1, 0]

    z = -.3
    y, h, err = fields(z)
    assert err <= 1e-10 and jnp.min(y) >= 0 and jnp.min(h) >= 0
    y0, h0, err0 = standard(k*jnp.exp(z), feed, theta, gas)
    assert err0 <= 1e-10
    for a, b in ((y, y0), (h, h0)):
        np.testing.assert_allclose(a, b, atol=5e-13, rtol=0)
    fd = (observe(z+1e-4)-observe(z-1e-4))/2e-4
    assert abs(fd) > 1e-6
    for diff in (jax.jacrev, jax.jacfwd):
        np.testing.assert_allclose(jax.jit(diff(observe))(z), fd, atol=2e-10, rtol=0)
    with pytest.raises(ValueError, match="shape"):
        solve(k, feed, theta, gas)
    for bad in (1000., -1000., jnp.nan):
        y, _, err = fields(bad)
        assert jnp.isinf(err) and jnp.isnan(y).all()


def test_invalid_precision():
    fixture = adsorption()
    with pytest.raises(ValueError, match="rate_precision"):
        compile_finite(*fixture, rate_precision="extra")
    with pytest.raises(ValueError, match="finite chemistry"):
        compile_axial_integrator(*f.configuration(), rate_precision="guarded")
    with pytest.raises(ValueError, match="guarded"):
        compile_finite(*fixture, log_speed_steps=(0,))
    for steps in [(1,), (-1,), (False,), (0, 0), (.2,), 0]:
        with pytest.raises(ValueError, match="log_speed_steps"):
            compile_finite(*fixture, rate_precision="guarded", log_speed_steps=steps)


def test_quadratic_retry_branch_and_singular_guard():
    from circx.mkm.reactors._quadratic_seed import retry_seed

    # A + B <-> 2A and C <-> D. A must remain absent when A0=0.
    matrix = jnp.array([[1., 0.], [-1., 0.], [0., -1.], [0., 1.]])
    terms = ((0, 0, 1, 0, 1), (0, 1, -1, 0, 0))
    initial = jnp.array([0., .5, .25, 0.])

    @jax.jit
    def run(h, scale):
        k = jnp.array([4., 4., .5, .5])*scale

        def residual(z):
            a, b, c, d = z
            net = jnp.stack((k[0]*a*b-k[1]*a*a, k[2]*c-k[3]*d))
            return z-initial-matrix@((h/scale)*net)

        return retry_seed(residual, initial, initial, True, k, h/scale, matrix,
                          terms, jnp.full(4, 1.e-11), None)

    for scale in (1.e-12, 1., 1.e12):
        np.testing.assert_allclose(run(1., scale), [0., .5, .1875, .0625],
                                   atol=1e-15, rtol=0)
    assert jnp.isnan(run(.5, 1.)).all()


def test_quadratic_retry_exact_root_and_existing_solution():
    from circx.mkm.reactors._quadratic_seed import retry_seed

    # 2A -> 2B, A0=.5, h=1, net=k*A^2. The positive root solves
    # A+2k*A^2=.5. Use the exact root even when the old proposal is NaN.
    matrix = jnp.array([[-2.], [2.]])
    initial = jnp.array([.5, 0.])

    @jax.jit
    def run(k, old):
        def residual(z):
            return z-initial-matrix[:, 0]*(k*z[0]**2)

        return retry_seed(residual, initial, old, True, k[None], 1., matrix,
                          ((0, 0, 1, 0, 0),), jnp.full(2, 1e-11), None)

    for k in (.01, 1., 1.e5):
        expected = 1/(1+np.sqrt(1+4*k))
        result = run(jnp.asarray(k), jnp.full(2, jnp.nan))
        np.testing.assert_allclose(result, [expected, .5-expected], atol=1e-13, rtol=0)
        np.testing.assert_array_equal(run(jnp.asarray(k), result), result)
