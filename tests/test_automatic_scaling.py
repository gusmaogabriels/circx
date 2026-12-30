"""Synthetic checks for automatic scaling of coupled implicit solves."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx
from circx.core.solvers.equilibrate import _raw_range, linear

jax.config.update("jax_enable_x64", True)


def test_screen_and_explicit_override():
    assert cx.BackwardEuler().scaling is None
    assert _raw_range(jnp.eye(2))
    assert not _raw_range(jnp.diag(jnp.array([1., 2.**-60])))
    assert not _raw_range(jnp.zeros((2, 2)))
    method = cx.BackwardEuler(scaling=(1., -1.))
    problem = cx.ODEProblem(lambda t, x, k: -k*x, jnp.ones(1))
    with pytest.raises(ValueError, match="positive"):
        cx.simulate(problem, 1., grid=jnp.arange(2.), method=method)


@pytest.mark.parametrize("power", [0, 170])
def test_auto_restores_physical_states_and_derivatives(power):
    # Same constraint in two different row units. The exact solution is (k, k, 2k).
    scale = jnp.array([10.**-power, 10.**power])
    method = cx.BackwardEuler(scaling="auto", constraint_atol=scale*1e-12)

    def balance(t, x, z, k):
        return scale * jnp.array([z[0]+z[1]-3*x[0], z[0]-z[1]+x[0]])

    problem = cx.DAEProblem(lambda t, x, z, k: k*jnp.ones_like(x),
                            balance, jnp.zeros(1), jnp.zeros(2))

    def end(k):
        return cx.simulate(problem, k, grid=jnp.arange(2.), method=method).states[-1]

    y, dy = jax.jit(lambda k: jax.jvp(end, (k,), (1.,)))(.75)
    np.testing.assert_allclose(y, [.75, .75, 1.5], rtol=1e-12)
    np.testing.assert_allclose(dy, [1., 1., 2.], rtol=1e-12)
    pullback = jax.grad(lambda k: end(k) @ jnp.array([1., -2., 2.]))
    np.testing.assert_allclose(jax.jit(pullback)(.75), 3., rtol=1e-12)


def test_zero_root_with_unequal_tolerances():
    matrix = jnp.array([[2.**-54, 1.], [1., 1.]])
    bounds = jnp.array([2.**-116, 2.**-40])

    def y(k):
        return linear(matrix, k*jnp.array([1., 2.]), bounds, "auto")[0]

    np.testing.assert_allclose([jax.jacfwd(y)(0.), jax.grad(y)(0.)], 1., rtol=1e-13)


def test_large_triangular_solve_and_transpose():
    big = 2.**600
    matrix = jnp.array([[1., 0.], [1., 1./big]])
    f = lambda b: linear(matrix, b, jnp.ones(2), "auto")
    y, back = jax.vjp(jax.jit(f), jnp.full(2, big))
    np.testing.assert_array_equal(y, [big, 0.])
    np.testing.assert_array_equal(back(jnp.array([0., 1.]))[0], [-big, big])
