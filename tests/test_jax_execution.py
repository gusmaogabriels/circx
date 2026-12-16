"""Compiled transport, collocation, structured layout and fixed-buffer CSP."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.core.collocation import gll_setup
from circx.core.csp_integrator import solve, solve_padded
from circx.core.integration.transport import rk2, transport
from circx.core.solvers.structured_linear import LocalChainLayout

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_boundary_and_shared_face_mass(dtype):
    weights = jnp.array([2.0, 1.0, 1.0], dtype)
    x = jnp.zeros((10, 3), dtype)
    inlet = jnp.array([0.0, 0.18, 0.0], dtype)
    fo = jnp.array([0.173909, 0.226226, 0.137367], dtype)
    for y in (x, x.at[:9, 1].set(0.99).at[-1, 2].set(0.99)):
        z, ok, flux, alpha = rk2(y, inlet, 0.361105, fo, weights)
        computed, valid = transport(y, inlet, 0.361105, fo, weights)
        assert ok and valid
        assert z.min() >= 0 and (1 - z @ weights).min() > 0 and alpha.min() < 1
        assert computed.dtype == dtype
        tol = 10 * jnp.finfo(dtype).eps
        np.testing.assert_allclose(z, computed, atol=tol)
        delta = (z[:-1] - y[:-1]).sum(0) + 0.5 * (z[-1] - y[-1])
        np.testing.assert_allclose(delta, flux[0] - flux[-1], atol=tol)


def test_dynamic_values_compile_once_and_differentiate():
    y = jnp.linspace(0.04, 0.10, 18).reshape(6, 3)
    inlet = jnp.array([0.05, 0.07, 0.04])
    fo = jnp.array([0.08, 0.07, 0.06])
    w = jnp.array([2.0, 1.0, 1.0])

    def response(u, d):
        z, ok = transport(y, inlet, u, d, w, 0.73, substeps=3)
        return jnp.where(ok, z[-2, 0], jnp.nan)

    u = jnp.asarray(0.32)
    fn = jax.jit(response)
    compiled = fn.lower(u, fo).compile()
    a, b = compiled(u, fo), compiled(u + 0.01, fo * 1.1)
    assert jnp.isfinite(a) and jnp.isfinite(b) and a != b
    np.testing.assert_allclose(
        jax.jit(jax.vmap(response))(jnp.stack((u, u + 0.01)), jnp.stack((fo, fo * 1.1))), [a, b]
    )
    grad = jax.jit(jax.grad(response, argnums=(0, 1)))(u, fo)
    du, dd = jnp.array(0.3), fo * 0.4
    tangent = jax.jvp(response, (u, fo), (du, dd))[1]
    eps = 1e-5
    finite = (compiled(u + eps * du, fo + eps * dd) - compiled(u - eps * du, fo - eps * dd)) / (
        2 * eps
    )
    np.testing.assert_allclose(grad[0] * du + grad[1] @ dd, tangent, atol=1e-13)
    np.testing.assert_allclose(tangent, finite, rtol=1e-6, atol=1e-10)


def test_periodic_order_and_conservation():
    errors = []
    for n in (32, 64, 128):
        x = jnp.arange(n) / n
        y = (0.25 + 0.12 * jnp.sin(2 * jnp.pi * x))[:, None]
        expected = 0.25 + 0.12 * jnp.exp(-0.001 * 0.2 * (2 * jnp.pi) ** 2) * jnp.sin(
            2 * jnp.pi * (x - 0.2)
        )
        z, ok = transport(
            y, None, 0.2 * n, jnp.array([0.001 * 0.2 * n * n]), jnp.ones(1), substeps=n
        )
        assert ok
        np.testing.assert_allclose(z.sum(), y.sum(), atol=1e-12, rtol=0)
        errors.append(float(jnp.max(jnp.abs(z[:, 0] - expected))))
    assert min(np.log2(np.asarray(errors[:-1]) / errors[1:])) > 1.9


def test_reject_invalid():
    y = jnp.zeros((4, 1)).at[0, 0].set(0.2)
    for co, d in [(-1.0, 0.0), (7.0, 0.0), (0.1, -0.2), (0.1, jnp.nan)]:
        assert not transport(y, jnp.array([0.0]), co, jnp.array([d]), jnp.ones(1))[1]
    with pytest.raises(ValueError, match="substeps"):
        transport(y, None, 0.1, jnp.zeros(1), jnp.ones(1), substeps=0)


def test_layout_mask_and_gll_gradient():
    layout = LocalChainLayout(((0,), (2, 3)), ((1,), ()), (4,))
    indices, valid = layout._indices(layout.retained)
    np.testing.assert_array_equal(indices, [[0, 0], [2, 3]])
    np.testing.assert_array_equal(valid, [[True, False], [True, True]])
    np.testing.assert_array_equal(
        layout._pattern(),
        [[1, 1, 1, 1, 1], [1, 1, 0, 0, 1], [1, 0, 1, 1, 1], [1, 0, 1, 1, 1], [0, 0, 0, 0, 1]],
    )

    def integral(t):
        nodes, weights, _ = gll_setup(8, 0.0, t)
        return weights @ nodes**3

    np.testing.assert_allclose(jax.jit(jax.grad(integral))(2.0), 8.0, atol=1e-12)


def test_csp_reusable_device_buffers():
    def rhs(x):
        return jnp.zeros_like(x)

    def run(x, stop):
        return solve_padded(rhs, x, t1=stop, h_init=0.2, budget=6, n_csp_iter=0)

    compiled = jax.jit(run).lower(jnp.array([1.0]), 0.5).compile()
    for value, end in [(1.0, 0.5), (2.0, 0.8)]:
        x = jnp.array([value])
        ts, ys, _, count = compiled(x, end)
        assert ts[int(count) - 1] == end
        host = solve(
            rhs, x, t1=end, h_init=0.2, budget=6, n_csp_iter=0, constraint_fn=lambda row: row.sum()
        )
        np.testing.assert_allclose(ys[: int(count)], host["y"])
        np.testing.assert_allclose(host["constraint_violation"], value)
