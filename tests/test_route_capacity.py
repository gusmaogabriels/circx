"""Original species and occupied pools at the binary rounding boundary."""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("dtype,p", [(np.float32, 25), (np.float64, 54)])
def test_occupied_pool_boundary(dtype, p):
    # Rounding the sum of occupied sites first gives exactly one for
    # all these inputs. The small remaining vacancy can drive unit flux.
    d = 2.0**-p
    matrix = [[1], [0]]
    law = cx.RouteMassAction(
        matrix, lambda t, q: ([q], [0.0]), pools=[[1, 1]], capacities=[1.0]
    )

    def check(y):
        k = jnp.asarray(1 / d, dtype)
        part = cx.chemical_dae(matrix, law, y, admissible=lambda *args: True)
        result = cx.simulate(part.problem, k, grid=jnp.zeros(1, dtype))
        rate = lambda x, a: law(0.0, x, a)[0][0]
        _, slope = jax.jvp(rate, (y, k), (jnp.zeros_like(y), k))
        value, (dy, dk) = jax.value_and_grad(rate, argnums=(0, 1))(y, k)
        return result.success, value, slope, dy, dk

    y = np.array([[1, d], [d, 1], [0.5, 0.5], [0.5, 0.5-d], [0.5-d, 0.5]], dtype)
    ok, value, slope, dy, dk = jax.jit(jax.vmap(check))(y)
    expected = np.array([-1, -1, 0, 1, 1], dtype)
    np.testing.assert_array_equal(ok, expected >= 0)
    np.testing.assert_array_equal(value, expected)
    np.testing.assert_array_equal(slope, expected)
    np.testing.assert_array_equal(dk, d * expected)
    np.testing.assert_array_equal(dy, np.full_like(y, -1 / d))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_integer_counts_and_reordered_trace(dtype):
    # 3*y can itself round to one. The last trace must also survive
    # cancellation of the full and half-site contributions in either order.
    tiny = 2.0**(-100 if dtype == np.float32 else -200)
    third = dtype(1 / 3)
    law = cx.RouteMassAction(
        [[0], [0], [0], [1]], lambda t, q: ([1.0], [0.0]),
        pools=[[3, 1, 1, 1], [0, 1, 1, 0]], capacities=[1.0, 2.0],
    )
    rows = np.array([
        [third, 0, 0, 0], [0, tiny, 0.5, 0.5], [0, 0.5, 0.5, tiny],
        [np.nextafter(third, dtype(0)), 0, 0, 0],
    ], dtype)
    exact = np.array([
        float(1 - sum(w * Fraction(float(x)) for w, x in zip((3, 1, 1, 1), row)))
        for row in rows
    ], dtype)

    def run(y):
        return law(0.0, y, None)[0][0], law.feasible(0.0, y, None)

    value, valid = jax.jit(jax.vmap(run))(rows)
    np.testing.assert_array_equal(value, exact)
    np.testing.assert_array_equal(valid, exact >= 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_subnormal_occupancy_at_capacity(dtype):
    tiny = np.nextafter(dtype(0), dtype(1))
    law = cx.RouteMassAction(
        [[1], [0], [0]], lambda t, q: ([1.0], [0.0]), pools=[[1, 1, 0]], capacities=[1.0]
    )
    rows = np.array([[1, tiny, 0], [1, 0, tiny], [0.5, tiny, 0], [1, -0.0, 0]], dtype)
    valid = jax.jit(jax.vmap(lambda y: law.feasible(0.0, y, None)))(rows)
    np.testing.assert_array_equal(valid, [False, True, True, True])
