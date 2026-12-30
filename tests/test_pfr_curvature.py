"""Closed-form gas exchange with a separately equilibrated site pool."""

import jax
import jax.numpy as jnp
import numpy as np

from circx import solve
from circx.mkm.pssh import pssh


def _cell():
    matrix = jnp.array([[-1., 1., 0., 0.], [1., -1., 0., 0.],
                        [0., 0., -1., 1.], [0., 0., 1., -1.]])
    return pssh(matrix, ["A_g", "B_g", "*_s", "Z*_s"], fnormalized=False)


def _run(model, log_speed, *, flow=1., inlet=.8, floor=1e-9, frozen=False):
    rates = jnp.log(jnp.array([1.2, .3, 1., 1.])).at[:2].add(log_speed)
    state = jnp.array([inlet * flow, (1. - inlet) * flow, .5, .5, flow])
    return solve(model, [rates], state, 1., 1e5, 300., rhoa=6.022e23 * flow,
                 tau_min=floor, tau_max=.25, budget=192, freeze_tau=frozen,
                 max_dxg=10., max_dxl=10., max_rel_dxg=10.,
                 saveat=jnp.array([0., .125, .375, .375, .75, 1.]))


def test_pfr_predictor_curvature_and_units():
    with jax.enable_x64(True):
        model = _cell()
        for scale in (1., 1e-90):
            out = _run(model, 0., flow=scale)
            assert bool(out['success']) and np.all(out['save_mask'])
            t = np.asarray(out['save_Ws'])
            y = np.asarray(out['save_ys'])
            assert np.min(y) >= 0. and float(out['max_checks']['negative_state']) == 0.
            np.testing.assert_allclose(y[:, 0] / scale, .2 + .6 * np.exp(-1.5*t),
                                       rtol=2e-4, atol=2e-7)
            np.testing.assert_allclose(y[:, :2].sum(1) / scale, 1., rtol=0., atol=1e-13)
            np.testing.assert_array_equal(y[2], y[3])
            assert np.max(np.diff(out['Ws'])) <= .25
        fixed = _run(model, 0., floor=.25)
        assert bool(fixed['success'])
        # A requested point may shorten a fixed step. No other subdivisions.
        np.testing.assert_array_equal(np.asarray(fixed['Ws'])[fixed['valid_mask']],
                                      [0., .125, .375, .625, .75, 1.])
        # A fast exchange must shorten even a fixed proposal at depletion.
        # Check the raw predictor, not just the saved gas amounts.
        fast = _run(model, np.log(8.), floor=.25)
        assert bool(fast['success']) and 0. < float(fast['Ws'][1]) < .125
        assert float(fast['max_checks']['negative_state']) == 0.
        assert not bool(_run(model, 0., flow=0.)['success'])


def test_pfr_frozen_curvature_sensitivity():
    with jax.enable_x64(True):
        model = _cell()

        def outlet(q):
            out = _run(model, q, frozen=True)
            return out['save_ys'][-1, 0], (out['Ws'], out['success'])

        q = jnp.float64(0.)
        value, tangent, (points, success) = jax.jvp(
            outlet, (q,), (jnp.float64(1.),), has_aux=True)
        assert bool(success)
        # Heun amplification of the displacement from equilibrium.
        z = 1.5 * np.diff(np.asarray(points)) * np.exp(1e-20j)
        expected = .2 + .6 * np.prod(1. - z + .5*z*z)
        reverse = jax.grad(lambda x: outlet(x)[0])(q)
        np.testing.assert_allclose(value, expected.real, rtol=0., atol=2e-13)
        np.testing.assert_allclose([tangent, reverse], expected.imag / 1e-20,
                                   rtol=1e-10, atol=1e-12)
