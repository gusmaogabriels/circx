"""Partial-equilibrium species at a face, in motion and after depletion."""
import jax
import jax.numpy as jnp
import numpy as np

import circx as cx


jax.config.update("jax_enable_x64", True)
M = [[-1.], [-1.], [1.], [1.]]


def _pair(y0):
    def rates(t, y, p):
        return y[:1] * y[1:2], y[2:3] * y[3:]

    return cx.chemical_dae(M, rates, y0, equilibrium_reactions=[0],
                           transport=lambda t, y, p: jnp.stack([p, 0., 0., 0.]))


def test_stationary_equilibrium_reconstruction():
    # AB = CD, including exactly absent A and C at a regular root.
    rows = np.array([[u*d, b, u*b, d] for b, d in [(1., 1.5), (2., 1.), (1., 4.)]
                     for u in (0., 2.**-54, 2.**-53, 2.**-51)])

    def solve(y):
        part = _pair(y)
        result = cx.simulate(part.problem, 0., grid=np.linspace(0., 1., 17))
        return result.success, result.states, part.species_states(result.states)

    ok, states, species = jax.jit(jax.vmap(solve))(rows)
    assert ok.all()
    for y, x, inside in zip(rows, states, species, strict=True):
        part = _pair(y)
        np.testing.assert_array_equal(inside, np.broadcast_to(y, inside.shape))
        np.testing.assert_array_equal(part.species_states(x), inside)
        np.testing.assert_array_equal(part.species_states(x[0]), y)


def test_exchange_with_feed_velocity_and_derivatives():
    part = _pair(jnp.array([0., 1., 0., 1.5]))
    times = np.linspace(0., 1., 9)
    method = cx.BackwardEuler(root_atol=2e-13, root_rtol=2e-13, constraint_atol=2e-13)

    def run(p):
        out = cx.simulate(part.problem, p, grid=times, method=method)
        return part.species_states(out.states), part.species_velocity(1., out.states[-1], p)

    # A feed gives extent s/(2.5+s) with s = p*t. The three invariants
    # are affine in time, so the same formula holds at every BE endpoint.
    p = .5
    s = p * times
    e = s / (2.5 + s)
    expected = np.column_stack((s-e, 1-e, e, 1.5+e))
    de = 2.5 / (2.5 + s)**2
    dy = np.column_stack((1-de, -de, de, de))
    y, velocity = jax.jit(run)(p)
    np.testing.assert_allclose(y, expected, rtol=0, atol=3e-13)
    np.testing.assert_allclose(velocity, p*dy[-1], rtol=0, atol=3e-13)
    for transform in (jax.jacfwd, jax.jacrev):
        actual = jax.jit(transform(lambda q: run(q)[0]))(p)
        np.testing.assert_allclose(actual, times[:, None]*dy, rtol=0, atol=2e-12)


def test_depletion_preserves_small_current_inventory():
    # Unit washout at A=B, so both inventories halve at each BE step.
    part = cx.chemical_dae([[-1.], [1.]], lambda t, y, p: (y[:1], y[1:]), jnp.ones(2),
                           equilibrium_reactions=[0], transport=lambda t, y, p: -y)
    method = cx.BackwardEuler(root_atol=1.e-30, root_rtol=1.e-9, constraint_atol=1.e-12)
    out = cx.simulate(part.problem, None, grid=np.arange(61.), method=method)
    assert out.success
    np.testing.assert_allclose(part.species_states(out.states[-1]), 2.**-60, atol=0, rtol=1.e-9)
