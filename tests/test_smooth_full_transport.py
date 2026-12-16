"""Smooth face reconstruction in a fully kinetic, two-gas synthetic bed."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx
from circx.core.integration.transport import stage
from circx.mkm.reactors.tcat_full import _native_transport, build_full_model
from tests import _tcat_declared_fixture as case


def _case():
    mechanism, bed, grid, ops = case.configuration()
    mechanism.equilibrated_steps = ()
    mechanism.n_slots = 3
    mechanism.steps[0].update(forward_index=1, reverse_index=2,
                              equilibrium_index=None, constraint=None)
    ops.update(dispersion=case.DISPERSION)
    return mechanism, bed, grid, ops


@pytest.mark.parametrize("velocity", ["psu-variable", "frozen"])
def test_stage_flux_balance_and_boundary(velocity):
    with jax.enable_x64(True):
        mech, bed, grid, ops = _case()
        model = build_full_model(mech, bed, grid, ops, velocity=velocity,
                                 transport="smooth_upwind2")
        c = jnp.array([[.13, .01], [.16, .02], [.21, .03], [.19, .035]])
        y = c / case.TOTAL
        state = model.pack(c[1:], jnp.zeros((4, 1)))
        args = (jnp.zeros(3), jnp.array([0., 1.]), jnp.stack([c[0], c[0]]))
        dc = model.unpack(model.rhs(0., state, args))[0]
        h, dz = 1.e-3, 1. / 3.
        co = h * case.VELOCITY / (case.EPS * dz)
        fo = h * jnp.array(case.DISPERSION) / dz**2
        z, ok, flux, alpha = stage(
            y[1:], y[0], co, fo, jnp.array([1.25, 1.]),
            case.INERT if velocity == "psu-variable" else None, scheme="smooth_upwind2")
        assert ok
        np.testing.assert_array_equal(alpha, 1.)
        np.testing.assert_allclose(dc * h / case.TOTAL, z-y[1:], atol=1e-15)
        np.testing.assert_allclose((dc[0]+dc[1]+.5*dc[2])*h/case.TOTAL,
                                   flux[0]-flux[-1], atol=1e-15)


def test_clean_start_and_default_stencil_are_distinct():
    with jax.enable_x64(True):
        params = _case()
        raw = build_full_model(*params)
        smooth = build_full_model(*params, transport="smooth_upwind2")
        args = (jnp.array([.2, .3, .1]), jnp.array([0., 1.]),
                jnp.array([[.1, .0], [.1, .0]]))
        empty = jnp.zeros(raw.state_size)
        assert raw.rhs(0., empty, args)[2] < 0.
        assert jnp.min(smooth.rhs(0., empty, args)) >= 0.
        params[2].outlet = "convective"
        with pytest.raises(ValueError, match="psu outlet"):
            build_full_model(*params, transport="smooth_upwind2")


def test_full_implicit_fit_direction():
    with jax.enable_x64(True):
        model = build_full_model(*_case(), transport="smooth_upwind2")
        c = jnp.array([[.16, .02], [.21, .03], [.19, .035]])
        grid = jnp.linspace(0., .1, 6)
        initial = model.pack(c, jnp.full((4, 1), .1))
        problem = cx.ODEProblem(model.rhs, initial, model.admissible)
        inlet = jnp.tile(jnp.array([.13, .01]), (6, 1))

        def signal(log_k):
            k = jnp.array([.2, .3*jnp.exp(log_k), .1])
            result = cx.simulate(problem, (k, grid, inlet), grid=grid,
                                 method=cx.BackwardEuler(root_atol=1e-13, root_rtol=1e-12))
            return jnp.where(result.success, result.states[-1, 4], jnp.nan)

        f = jax.jit(signal)
        ad = jax.jit(jax.grad(signal))(.0)
        np.testing.assert_allclose(jax.jacfwd(signal)(.0), ad, rtol=1e-8)
        assert abs(ad) > 1.e-5
        for h in (1.e-4, -1.e-4):
            fd = (-3*f(0.)+4*f(h)-f(2*h))/(2*h)
            np.testing.assert_allclose(fd, ad, rtol=1.e-5)


def test_spatial_order_with_variable_velocity():
    with jax.enable_x64(True):
        errors = []
        for n in (41, 81, 161):
            bed = SimpleNamespace(length_m=1., void_fraction=.5)
            grid = SimpleNamespace(n_nodes=n, convection='upwind2', outlet='psu')
            ops = dict(concentration_total=1., superficial_velocity=.1,
                       inert_feed_fraction=.8, injector_fraction=1., injector_species=None,
                       void_fraction=.5, dispersion=(0.,), gradient=np.zeros((n-1, n)))
            tr = _native_transport(bed, grid, ops, ("A",), "psu-variable", smooth_upwind2=True)
            x = np.linspace(0., 1., n)
            c = .2 * np.exp(x)
            rate = tr(0., None, None, jnp.array(c)[:, None], (), ())['gas_rhs'][:, 0]
            exact = -.16 * c / (1-c)**2
            # Compare exactly the same physical interval at each refinement.
            # The error coefficient increases towards the right boundary.
            interior = (x[1:] >= .1) & (x[1:] <= .9)
            errors.append(np.max(abs(rate[interior]-exact[1:][interior])))
        assert np.min(np.log2(np.array(errors[:-1])/errors[1:])) > 1.8
