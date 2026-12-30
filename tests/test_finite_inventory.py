"""Kinetic axial controls with synthetic inputs and no imported campaign."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.mkm.reactors.tcat_declared import compile_axial_integrator
from tests import _tcat_declared_fixture as f
from tests.test_dissociation import switch_configuration

jax.config.update("jax_enable_x64", True)


def five_steps():
    """Restore finite dissociation, with the fourth reverse rate supplied by closure."""
    m, bed, grid, ops = switch_configuration("upwind2")
    a, b, c, d, e = m.steps
    c = dict(c, constraint=None, equilibrium_index=None, forward_index=4, reverse_index=5)
    d = dict(d, forward_index=6, reverse_index=7, constraint={"kind": "thermodynamic_closure"})
    e = dict(e, forward_index=8, reverse_index=9)
    m.steps = (a, b, c, d, e)
    m.equilibrated_steps = ()
    m.n_slots = 10
    return m, bed, grid, ops


def packed(x):
    # Overall K=1 on this mole-fraction basis for CO + 1/2 O2 -> CO2.
    a, b, c, d, e, fwd_rev, g, h, i = x
    reverse = g * (a/b) * jnp.sqrt(c/d * e/fwd_rev) * (h/i)
    return jnp.stack((a, b, c, d, e, fwd_rev, g, reverse, h, i))


def compile_finite(*args, **kwargs):
    return compile_axial_integrator(*args, chemistry="finite", scheme="inventory",
                                    rate_basis="per-site", **kwargs)


def test_finite_cell_and_transport_only():
    # A + * <-> A*. Eliminate the closed-cell gas via C = C0 - beta theta.
    m, bed, grid, ops = f.configuration()
    ops["dispersion"] = f.DISPERSION
    m.steps = (dict(m.steps[0], forward_index=0, reverse_index=1,
                    equilibrium_index=None, constraint=None),)
    m.equilibrated_steps = ()
    solve, _ = compile_finite(m, bed, grid, ops)
    gas = jnp.tile(jnp.array([.4, .1]), (4, 1))
    empty = jnp.zeros((4, 1))
    k = jnp.array([8., 2.])
    result = jax.jit(solve.reaction_step)(gas, empty, k)
    beta = f.CT * f.RHO / f.EPS
    a = f.DT * 8 * beta
    b = 1 + f.DT * (8 * (.4 + beta) + 2)
    c = f.DT * 8 * .4
    root = 2*c / (b + np.sqrt(b*b - 4*a*c))
    assert result["valid"] and result["equilibrium_extent"].shape == (4, 0)
    np.testing.assert_allclose(result["surface"][1:], root, atol=1e-14, rtol=0)
    np.testing.assert_allclose(result["gas"][1:, 0], .4 - beta*root, atol=1e-14, rtol=0)
    assert result["gas"][0, 0] == .4
    inert, theta, error = solve(jnp.zeros(2), gas, empty, gas[1:])
    assert 0 <= error <= 8 * np.finfo(np.float64).eps
    np.testing.assert_array_equal(theta, 0.)
    np.testing.assert_allclose(inert, np.broadcast_to(gas[1:], inert.shape), atol=1e-14)


def test_five_pairs_balances_and_gradients():
    m, bed, grid, ops = five_steps()
    solve, _ = compile_finite(m, bed, grid, ops)
    assert solve.contract["equilibrium_positions"] == ()
    k = packed(jnp.array([4., 2., 2., 1., 40., 20., 1., 2., 4.]))
    gas = jnp.tile(jnp.array([.2, 1., .05]), (11, 1))
    theta = jnp.tile(jnp.array([.02, .2, .05, .08]), (11, 1))
    result = jax.jit(solve.reaction_step)(gas, theta, k)
    assert result["valid"]
    a, b, c, d, e = result["kinetic_extent"].T
    dt = ops["dt"]
    surface = result["surface"]
    free = 1 - surface.sum(axis=1)
    assert free.min() >= 0 and c.min() > 0
    np.testing.assert_allclose(c, dt*(k[4]*surface[:, 1]*free - k[5]*surface[:, 2]**2),
                               atol=1e-13)
    np.testing.assert_allclose(surface-theta, np.stack((a-d, b-c, 2*c-d, d-e), axis=1),
                               atol=1e-13)
    beta = bed.site_density_mol_per_kg * bed.bulk_density_kg_per_m3 / bed.void_fraction
    np.testing.assert_allclose((result["gas"]-gas)[1:],
                               beta*np.stack((-a, -b, e), axis=1)[1:], atol=1e-13)

    def observe(x):
        rates = k.at[4:6].multiply(jnp.exp(x))
        return solve(rates, gas[:4], theta, gas[1:])[1][-1, -1, 2]

    h = 1e-5
    fd = (observe(h)-observe(-h))/(2*h)
    assert abs(fd) > 1e-4
    forward = jax.jit(jax.jacfwd(observe))(0.)
    reverse = jax.jit(jax.grad(observe))(0.)
    np.testing.assert_allclose([forward, reverse], fd, rtol=1e-6)
    m.steps = m.steps[::-1]
    permuted, _ = compile_finite(m, bed, grid, ops)
    other = permuted.reaction_step(gas, theta, k)
    for key in ("surface", "gas"):
        np.testing.assert_allclose(other[key], result[key], atol=1e-13, rtol=0.)


def test_reject_unsupported_or_failed_finite():
    with pytest.raises(ValueError, match="no QE"):
        compile_finite(*switch_configuration("upwind1"))
    m, bed, grid, ops = five_steps()
    with pytest.raises(ValueError, match="at least one"):
        compile_axial_integrator(m, bed, grid, ops)
    solve, _ = compile_finite(m, bed, grid, ops, iterations=0)
    gas, surface, error = solve(jnp.ones(10), jnp.ones((3, 3)),
                                jnp.zeros((11, 4)), jnp.ones((10, 3)))
    assert jnp.isinf(error) and jnp.isnan(gas).all() and jnp.isnan(surface).all()
    m.multisite = {}
    with pytest.raises(ValueError, match="single site"):
        compile_finite(m, bed, grid, ops)
    m.multisite = None
    m.steps[0]["gas_product"] = "CO2"
    with pytest.raises(ValueError, match="diagonal"):
        compile_finite(m, bed, grid, ops)


def test_overfill_smaller_than_ulp_of_capacity():
    m, bed, grid, ops = five_steps()
    solve, _ = compile_finite(m, bed, grid, ops)
    gas = jnp.tile(jnp.array([.4, .1, 0.]), (11, 1))
    rates = jnp.zeros(10).at[0].set(1.)
    step = jax.jit(solve.reaction_step)
    for extra in (0., 2.**-56, 2.**-53, 2.**-52):
        theta = jnp.tile(jnp.array([.5, .5, extra, 0.]), (11, 1))
        result = step(gas, theta, rates)
        if extra == 0:
            assert result['valid']
            np.testing.assert_array_equal(result['kinetic_extent'], 0.)
        else:
            assert not result['valid']
            assert jnp.isnan(result['kinetic_extent']).all()


def test_nearly_saturated_reversible_conversion():
    """The one independent conversion extent has a monotone scalar equation."""
    import math

    m, bed, grid, ops = five_steps()
    solve, _ = compile_finite(m, bed, grid, ops)
    step = jax.jit(solve.reaction_step)
    gas = jnp.zeros((11, 3))
    forward, reverse, loss = 1e7, 4e23, 1e11
    k = jnp.array([0., 0., 0., 0., 0., 0., forward, reverse, loss, 0.])
    h = ops["dt"]
    for p0 in (0., 1e-9):
        initial = [.1, .03, .8699, p0]
        result = step(gas, jnp.tile(jnp.array(initial), (11, 1)), k)
        assert result["valid"]
        # A + C <-> P + vacancy, with independent desorption P -> gas.
        # Express P and the vacancy in terms of the net conversion.
        lo, hi = 0., initial[0]
        for _ in range(65):
            extent = (lo + hi) / 2
            a, b, c = initial[0] - extent, initial[1], initial[2] - extent
            p = (p0 + extent) / (1. + h * loss)
            vacancy = math.fsum([1., -a, -b, -c, -p])
            if h * (forward * a * c - reverse * p * vacancy) > extent:
                lo = extent
            else:
                hi = extent
        surface = np.asarray(result["surface"])
        np.testing.assert_allclose(surface, np.broadcast_to([a, b, c, p], surface.shape),
                                   rtol=2e-9, atol=1e-24)
        for a, b, c, p in surface:
            vacancy = math.fsum([1., -a, -b, -c, -p])
            assert vacancy > 0.
            change = h * (forward * a * c - reverse * p * vacancy)
            assert abs(a - initial[0] + change) <= 1e-10
            assert abs(p - p0 - change + h * loss * p) <= 1e-10


def test_clean_seed_solves_original_interval_and_tangent():
    # A short Newton budget exposes the need for a better initial guess.
    m, bed, grid, ops = five_steps()
    h = ops["dt"] = .00075
    k = jnp.array([1., 1., 1.e3, 1.e4, 1.e5, 1.e4, 1., 1., 1., 1.])
    gas = jnp.zeros((11, 3)).at[1:, 1].set(3.)
    theta = jnp.zeros((11, 4))
    solve, _ = compile_finite(m, bed, grid, ops, iterations=4, startup_seed=True)

    def oxygen(x):
        result = solve.reaction_step(gas, theta, k.at[2].multiply(jnp.exp(x)))
        return result["surface"][1, 2], result

    (c, state), grad = jax.jit(jax.value_and_grad(oxygen, has_aux=True))(0.)
    assert state["valid"] and jnp.max(jnp.abs(state["raw_residual"])) <= 1.e-10
    # Closed cell with no carbon. Eliminate gas through the oxygen inventory,
    # and differentiate the two remaining backward Euler equations directly.
    beta = bed.bulk_density_kg_per_m3 * bed.site_density_mol_per_kg / bed.void_fraction
    b = state["surface"][1, 1]
    v = 1 - b - c
    p = 3 - beta*(b + c/2)
    np.testing.assert_allclose(state["gas"][1, 1], p, atol=1.e-11, rtol=0)
    a = h * k[2] / ops["concentration_total"]
    np.testing.assert_allclose([b + c/2, c/2], [a*p*v - h*k[3]*b,
                               h*(k[4]*b*v - k[5]*c*c)], atol=1.e-10, rtol=0)
    matrix = [[1 + a*(beta*v + p) + h*k[3], .5 + a*(beta*v/2 + p)],
              [h*k[4]*(b - v), .5 + h*(k[4]*b + 2*k[5]*c)]]
    tangent = np.linalg.solve(matrix, [a*p*v, 0.])[1]
    np.testing.assert_allclose(grad, tangent, rtol=1.e-9)
