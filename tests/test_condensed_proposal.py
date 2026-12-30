"""Check the small Newton proposal independently of full DAE acceptance."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx
from circx.core.integration.finite_rate import _condensed_correction, _condensed_jacobian

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_condensed_columns_and_row_pivot(dtype):
    # A nonlinear balance with a repeated reactant, including its zero face.
    def residual(z):
        a, b = z
        return jnp.stack((a * a - b, 3 * a + a * b - 1))

    @jax.jit
    @jax.vmap
    def proposal(z):
        jac = _condensed_jacobian(residual, z)
        return jac, _condensed_correction(jac, residual(z))

    states = np.array([[0, 0.5], [0.25, 0], [2, 0.25]], dtype=dtype)
    matrices, corrections = proposal(states)
    assert matrices.dtype == corrections.dtype == dtype
    for (a, b), matrix, step in zip(states, matrices, corrections, strict=True):
        exact = np.array([[2 * a, -1], [3 + b, a]], dtype=dtype)
        np.testing.assert_array_equal(matrix, exact)
        rhs = np.array([a * a - b, 3 * a + a * b - 1], dtype=dtype)
        np.testing.assert_allclose(exact @ step, rhs, atol=8 * np.finfo(dtype).eps, rtol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_condensed_unsafe_pivots_and_other_widths(dtype):
    eps = np.finfo(dtype).eps
    for matrix in (
        [[eps, 0], [0, 1]],
        [[1, 1], [1, 1 + 2 * eps]],
        [[1, 1], [1, 1]],
        [[0, 1], [0, 2]],
        [[0, 1], [1, 0]],
        [[2]],
        np.eye(3),
    ):
        mat = jnp.asarray(matrix, dtype)
        rhs = jnp.arange(1, len(mat) + 1, dtype=dtype)
        jac = _condensed_jacobian(lambda u: mat @ u, rhs)
        np.testing.assert_array_equal(jac, mat)
        actual = jax.jit(_condensed_correction)(mat, rhs)
        np.testing.assert_array_equal(actual, jnp.linalg.solve(mat, rhs))


@pytest.mark.parametrize("power,reverse,order", [
    (1, False, (1, 2)),
    (1, True, (2, 1)),
    (2, False, (2, 1)),
])
def test_tree_lift_and_closure_at_zero_flux(power, reverse, order):
    # m X + vacancy <-> A, A <-> B, 2 B <-> 2 vacancies.
    # The first two equalities determine A, B at zero route flux.
    matrix = np.array([[-power, 0, 0], [1, -1, 0], [0, 1, -2]])
    if reverse:
        matrix[:, 0] *= -1

    def coefficients(t, q):
        k, b = (1., q) if reverse else (q, 1.)
        return jnp.array([k, 2., 0.3]), jnp.array([b, 1., 0.4])

    law = cx.RouteMassAction(matrix, coefficients, pools=[[0, 1, 1]], capacities=[1.])
    part = cx.chemical_dae(matrix, law, [0.5, 0.2, 0.4], pssh_species=order)
    plan = part.problem.elimination
    assert plan.size == 1

    def evaluate(inputs):
        x, q = inputs
        z, closure = plan.lift(0., x[None], q, jnp.zeros(1, x.dtype), None)
        a, b = z if order[0] == 1 else z[::-1]
        return jnp.stack((a, b, closure[0]))

    def expected(inputs):
        x, q = inputs
        h = q * x**power
        v = 1 / (1 + 3 * h)
        return jnp.stack((h*v, 2*h*v, 0.3*(2*h*v)**2 - 0.4*v**2))

    inputs = jnp.array([[0., 0.8], [0.3, 1.1], [0.8, 1.5]])
    for transform in (lambda f: f, jax.jacfwd):
        actual = jax.jit(jax.vmap(transform(evaluate)))(inputs)
        wanted = jax.vmap(transform(expected))(inputs)
        np.testing.assert_allclose(actual, wanted, atol=2e-14, rtol=2e-14)
