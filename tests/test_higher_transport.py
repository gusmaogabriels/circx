"""Opt-in axial schemes. Simulate synthetic data only."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx
from circx.core.integration.transport import stage
from tests.test_guarded_rates import adsorption
from tests.test_finite_inventory import compile_finite

jax.config.update('jax_enable_x64', True)
SCHEMES = ('weno5z', 'muscl_outlet', 'oweno3', 'smooth_koren')


@pytest.mark.verification
def test_periodic_nonlinear_spatial_order():
    @jax.jit
    def spatial(y):
        _, ok, faces, alpha = stage(y[:, None], None, .025, jnp.zeros(1), jnp.ones(1),
                                    .75, scheme='weno5z')
        f = faces[:, 0] / .025
        return len(y) * (jnp.roll(f, 1) - f), ok, alpha.min()

    errors = []
    for n in [20, 40, 80, 160]:
        x = np.arange(n) / n
        y = .2 + .08*np.sin(2*np.pi*x)
        dz = -.75*.08*2*np.pi*np.cos(2*np.pi*x)/(1-y)**2
        rhs, ok, minimum = spatial(y)
        assert ok and minimum == 1
        errors.append(float(jnp.mean(abs(rhs-dz))))
    assert np.min(np.log2(np.array(errors[:-1])/np.array(errors[1:]))) > 4.8


def test_weno_square_translation():
    n = 128
    y = .25 * (np.arange(n)[:, None] < n//4)
    trial = cx.adaptive_transport(y, None, n/4, jnp.zeros(1), jnp.ones(1), scheme='weno5z')
    assert trial.success and trial.state.min() >= 0 and trial.state.max() <= .25+1e-12
    np.testing.assert_allclose(trial.state.sum(), y.sum(), atol=1e-12, rtol=0)
    assert jnp.mean(abs(trial.state - np.roll(y, n//4, axis=0))) < .005


@pytest.mark.parametrize('scheme', SCHEMES)
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('feed', [None, .65])
def test_inlet_replay_and_inventory(scheme, dtype, feed):
    y = np.asarray([[.2, .1], [.25, .12], [.0, .6], [0., .0], [.2, .12]], dtype)
    w = np.array([2., 1.], dtype)
    args = (y, np.array([.0, .15], dtype), dtype(.28), np.array([.01, .11], dtype),
            w, None if feed is None else dtype(feed))
    t = cx.adaptive_transport(*args, scheme=scheme)
    assert t.success and t.state.min() >= 0 and jnp.max(t.state @ w) < 1
    r = cx.replay_transport(*args, scheme=scheme, schedule=t.schedule)
    tol = 1.e-6 if dtype == np.float32 else 2.e-13
    assert r.success
    np.testing.assert_allclose(t.state, r.state, atol=tol, rtol=0)
    np.testing.assert_allclose(np.array([1, 1, 1, 1, .5]) @ (r.state-y),
                               r.boundary_transfer, rtol=0, atol=tol)


@pytest.mark.parametrize('scheme', SCHEMES)
def test_exit_and_rejection(scheme):
    # Both terminal faces use one transfer. A small exit carrier
    # must still restrict the schedule since it changes that transfer.
    y = jnp.array([[0.], [.2], [.1], [.3], [.98]])
    args = (y, jnp.array([.25]), .1, jnp.zeros(1), jnp.ones(1), .65)
    assert not cx.replay_transport(*args, scheme=scheme, schedule=jnp.ones(1)).success
    z, ok, faces, _ = stage(y, args[1], 1.e-4, *args[3:], scheme=scheme)
    assert ok
    tol = 8 * jnp.finfo(z.dtype).eps
    np.testing.assert_allclose(z[-1], y[-1], atol=tol, rtol=0)
    np.testing.assert_allclose(faces[-2], faces[-1], atol=tol, rtol=0)
    assert faces[-1, 0] >= 0
    assert not cx.adaptive_transport(y, -args[1], *args[2:], scheme=scheme).success


@pytest.mark.parametrize('scheme', SCHEMES)
@pytest.mark.gradient
def test_fixed_schedule_ad(scheme):
    x = jnp.array([[.08], [.11], [.13], [.19], [.17], [.16], [.15]])
    def f(q):
        return cx.replay_transport(x, jnp.array([.06]), .24*jnp.exp(q),
                                   jnp.array([.03]), jnp.ones(1), .8,
                                   scheme=scheme, schedule=jnp.array([.5, .5, 0.])).state
    fun = jax.jit(f)
    v = jnp.arange(x.size, dtype=x.dtype).reshape(x.shape)
    _, jv = jax.jit(lambda p: jax.jvp(f, (p,), (1.,)))(0.)
    pull = jax.jit(lambda p, w: jax.vjp(f, p)[1](w)[0])
    assert pull(0., jnp.zeros_like(v)) == 0.
    np.testing.assert_allclose(pull(0., v), jnp.vdot(jv, v), atol=1e-12, rtol=0)
    np.testing.assert_allclose(jv, (fun(1.e-5)-fun(-1.e-5))/2e-5, atol=2e-10, rtol=0)


def test_reject_unsupported_grid():
    y = jnp.full((3, 1), .1)
    with pytest.raises(ValueError, match='five nodes'):
        cx.adaptive_transport(y, jnp.array([.1]), .1, jnp.zeros(1), jnp.ones(1), scheme='weno5z')
    with pytest.raises(ValueError, match='open inlet'):
        cx.adaptive_transport(y, None, .1, jnp.zeros(1), jnp.ones(1), scheme='muscl_outlet')


@pytest.mark.parametrize('scheme', SCHEMES)
def test_axial_dispatch(scheme):
    mech, bed, grid, op = adsorption()
    grid.n_nodes, grid.convection, grid.spacing = 6, scheme, lambda L: L/5
    op.update(P_half=np.zeros((2, 5, 5)), q_half=np.zeros((2, 5)), gradient=np.zeros((5, 6)))
    solve, _ = compile_finite(mech, bed, grid, op)
    assert solve.contract['transport'] == scheme
    y, theta, err = solve(jnp.array([2., 1.]), jnp.full((9, 2), .1),
                          jnp.zeros((6, 1)), jnp.zeros((5, 2)))
    assert err <= 1.e-10 and jnp.min(y) >= 0 and jnp.min(theta) >= 0 and jnp.max(theta) <= 1.


@pytest.mark.parametrize('scheme', SCHEMES)
def test_carrier_roundoff_margin(scheme):
    y = jnp.array([[.998, 0], [.998, 0], [0, .998], [0, .998], [.998, 0]], jnp.float32)
    inlet = None if scheme == 'weno5z' else y[0]
    args = (y, inlet, jnp.float32(0.), jnp.array([.001, .08], y.dtype), jnp.ones(2, y.dtype))
    z, ok, _, a = jax.jit(lambda *xs: stage(*xs, scheme=scheme))(*args)
    eps = jnp.finfo(y.dtype).eps
    assert ok and a.min() < 1 and (1 - z.sum(axis=1)).min() > 8*eps
    t = cx.adaptive_transport(*args, scheme=scheme)
    assert t.success and t.steps == 1
    assert cx.replay_transport(*args, scheme=scheme, schedule=t.schedule).success
    constant = jnp.full((5, 1), 1-10*eps, y.dtype)
    out = cx.adaptive_transport(constant, None if inlet is None else constant[0],
                                .1, jnp.zeros(1, y.dtype), jnp.ones(1, y.dtype), scheme=scheme)
    assert out.success
    np.testing.assert_array_equal(out.state, constant)


@pytest.mark.parametrize('scheme', SCHEMES)
@pytest.mark.parametrize('dtype,scale', [(jnp.float32, 1.e-25), (jnp.float64, 1.e-180)])
@pytest.mark.gradient
def test_trace_limiter_transpose(scheme, dtype, scale):
    # Mix unequal dispersion, exact zeros, trace inventory and an O(1)
    # partner. Exercise both species at the same face.
    x = np.random.default_rng(10).random(size=(128, 11, 2))*.2
    x[x < .1] = 0.
    x[:, :, 0] *= scale
    fo, weights = jnp.array([0., .1], dtype), jnp.ones(2, dtype)
    seed = jnp.arange(20, dtype=dtype).reshape((10, 2))

    def check(z, q):
        def step(p):
            result = cx.replay_transport(z[1:], z[0], .11*jnp.exp(p), fo, weights,
                                         scheme=scheme, schedule=jnp.array([1., 0.], dtype))
            return result.state, result.success
        _, tangent, ok = jax.jvp(step, (q,), (jnp.ones_like(q),), has_aux=True)
        _, pb, valid = jax.vjp(step, q, has_aux=True)
        return ok & valid, jnp.vdot(seed, tangent), pb(seed)[0], pb(seed*0)[0]

    ok, forward, reverse, zero = jax.jit(jax.vmap(check, (0, None)))(
        jnp.asarray(x, dtype), jnp.asarray(0., dtype))
    assert ok.all() and jnp.all(zero == 0.)
    assert jnp.all(jnp.isfinite(forward) & jnp.isfinite(reverse))
    tol = 64*jnp.finfo(dtype).eps
    np.testing.assert_allclose(forward, reverse, atol=tol, rtol=tol)


@pytest.mark.parametrize('scheme', SCHEMES)
def test_independent_tracer(scheme):
    # With frozen velocity and ample carrier, a vanishing tracer must
    # not change the flux of an independent species at the mirrored exit.
    z = jnp.array([[0., .1], [0., .2], [0., .2], [.1, .2], [.1, 0.]])

    def advance(scale):
        field = z.at[:, 0].multiply(scale)
        result = cx.replay_transport(field[1:], field[0], .11, jnp.array([.1, .1]),
                                     jnp.ones(2), scheme=scheme, schedule=jnp.ones(1))
        return result.state[:, 1], result.success

    y, ok = jax.jit(jax.vmap(advance))(jnp.array([0., 1.e-99, .1, 1.]))
    assert ok.all()
    np.testing.assert_allclose(y - y[:1], 0., rtol=0., atol=2.e-15)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_explicit_plugin_stencil(scheme):
    from circx.mkm.reactors import tcat_fit

    mech, bed, grid, op = adsorption()
    grid.n_nodes, grid.convection, grid.spacing = 6, "upwind2", lambda length: length/5
    op.update(P_half=np.zeros((2, 5, 5)), q_half=np.zeros((2, 5)), gradient=np.zeros((5, 6)))
    fn = getattr(tcat_fit, "compile_finite_" + scheme)
    kwargs = dict(rate_basis="per-site", velocity="psu-variable")
    solver, _ = fn(mech, bed, grid, op, **kwargs)
    assert solver.contract["transport"] == scheme and grid.convection == "upwind2"
    assert solver.contract["rate_precision"] == "standard"
    grid.convection = "upwind1"
    with pytest.raises(ValueError, match="upwind2"):
        fn(mech, bed, grid, op, **kwargs)


@pytest.mark.parametrize("scheme", ["oweno3", "smooth_koren"])
def test_compact_stencils(scheme):
    from circx.core.integration.transport import _smooth_koren, _oweno3

    with pytest.raises(ValueError, match="four nodes"):
        stage(jnp.zeros((3, 1)), None, .1, jnp.zeros(1), jnp.ones(1), scheme="oweno3")
    # Smooth linear profile and a jump on either side of an otherwise flat stencil.
    for slope in (-.2, 0., .2):
        np.testing.assert_allclose(_smooth_koren(slope, slope), slope/2)
        np.testing.assert_allclose(_oweno3(slope, slope, slope), slope/2)
        np.testing.assert_allclose(_smooth_koren(-slope, slope), 0.)
        np.testing.assert_allclose(_oweno3(slope, 0., 0.), 0., atol=1e-12)
        np.testing.assert_allclose(_oweno3(0., 0., slope), 0., atol=1e-12)
    # Manufactured nonlinear flux on a monotone subinterval. No boundary or
    # extremum enters the spatial order estimate.
    errors = []
    for n in [32, 64, 128, 256]:
        x = jnp.arange(n) / n
        y = .2 + .08*jnp.sin(2*jnp.pi*x)
        _, ok, net, alpha = stage(y[:, None], None, .025, jnp.zeros(1),
                                  jnp.ones(1), .75, scheme=scheme)
        rhs = (jnp.roll(net[:, 0], 1) - net[:, 0])*n/.025
        exact = -.75*.08*2*jnp.pi*jnp.cos(2*jnp.pi*x)/(1-y)**2
        assert ok and alpha.min() == 1
        errors.append(float(jnp.mean(abs(rhs-exact)[(x < .125) | (x > .875)])))
    assert min(np.log2(np.array(errors[:-1])/np.array(errors[1:]))) > 2.7
