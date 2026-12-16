"""Gauss–Legendre–Lobatto nodes, quadrature weights and differentiation matrices."""

from functools import partial

import jax
import jax.numpy as jnp


def _legendre_poly_and_deriv(N, x):
    """Evaluate P_N and P'_N together, including the endpoints."""
    x = jnp.asarray(x, dtype=jnp.result_type(x, 0.0))
    if N == 0:
        return jnp.ones_like(x), jnp.zeros_like(x)

    # Differentiate the recurrence directly to avoid 0/0 at both endpoints.
    def recur(k, state):
        prev, curr, dprev, dcurr = state
        a = (2 * k + 1) * x
        p = (a * curr - k * prev) / (k + 1)
        dp = ((2 * k + 1) * curr + a * dcurr - k * dprev) / (k + 1)
        return curr, p, dcurr, dp

    start = (jnp.ones_like(x), x, jnp.zeros_like(x), jnp.ones_like(x))
    _, p, _, dp = jax.lax.fori_loop(1, N, recur, start)
    return p, dp


@partial(jax.jit, static_argnames=("N",))
def _gll_nodes_weights(N):
    """Compute the N+1 Lobatto nodes and weights on [-1,1]."""
    if N < 0:
        raise ValueError("degree must be nonnegative")
    if N == 0:
        return jnp.array([0.0]), jnp.array([2.0])
    if N == 1:
        return jnp.array([-1.0, 1.0]), jnp.ones(2)
    x0 = -jnp.cos(jnp.pi * jnp.arange(1, N) / N)

    def refine(state):
        count, x, _ = state
        p, dp = _legendre_poly_and_deriv(N, x)
        ddp = (2 * x * dp - N * (N + 1) * p) / (1 - x * x)
        step = dp / ddp
        return count + 1, x - step, jnp.max(jnp.abs(step))

    def needed(state):
        count, _, delta = state
        return (count < 30) & (delta > jnp.finfo(x0.dtype).eps)

    _, x, _ = jax.lax.while_loop(needed, refine, (0, x0, jnp.inf))
    nodes = jnp.concatenate((jnp.array([-1.0]), jnp.sort(x), jnp.array([1.0])))
    p, _ = _legendre_poly_and_deriv(N, nodes)
    return nodes, 2.0 / (N * (N + 1) * p**2)


@jax.jit
def _gll_diff_matrix(nodes):
    """Barycentric differentiation matrix with row sums zero."""
    nodes = jnp.asarray(nodes)
    eye = jnp.eye(nodes.size, dtype=bool)
    difference = jnp.where(eye, 1.0, nodes[:, None] - nodes[None, :])
    products = jnp.prod(difference, axis=1)
    off = jnp.where(eye, 0.0, (products[:, None] / products[None, :]) / difference)
    return off - jnp.diag(jnp.sum(off, axis=1))


@partial(jax.jit, static_argnames=("N",))
def gll_setup(N, t0, t1):
    """Map a static polynomial degree to nodes, weights and D on [t0,t1].

    Both endpoints stay dynamic so the same compiled rule supports different
    intervals, batching and derivatives. Use x64 for high-degree rules.
    """
    nodes, weights = _gll_nodes_weights(N)
    scale = (t1 - t0) / 2
    return t0 + scale * (nodes + 1), weights * scale, _gll_diff_matrix(nodes) / scale
