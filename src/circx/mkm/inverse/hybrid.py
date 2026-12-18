"""JAX limited-memory warm start with exact Newton refinement."""

import math

import jax
import jax.numpy as jnp

from ._compiled import newton


def _hybrid(gradient, terms, *, steps=8, memory=5):
    """Count every trial, including backtracks, against one shared budget."""
    try:
        import optax
    except ImportError as exc:
        raise ImportError("install circx[hybrid] to use the hybrid optimizer") from exc
    lbfgs = optax.scale_by_lbfgs(memory_size=memory)
    refine = newton(terms)

    @jax.jit
    def solve(q, data, free, tol, budget):
        # Reserve at least half the proposals for refinement on small budgets.
        limit = jnp.where(free.any(), jnp.minimum(steps, budget // 2), 0)
        empty = lbfgs.init(q)

        def advance(state):
            i, x, f, g, direction, scale, history, _ = state
            trial = jnp.where(free, x - scale * direction, x)
            grad, (value, _) = gradient(trial, data)
            score = jnp.where(free, grad, 0.0)
            valid = jnp.isfinite(value) & jnp.all(jnp.isfinite(grad)) & jnp.all(jnp.isfinite(trial))
            first = i == 0
            decrease = (value < f) & (value <= f - 1.0e-4 * scale * (g @ direction))
            accept = valid & (first | decrease)

            def update():
                # A nonpositive secant curvature invalidates the inverse
                # Hessian update. Restart from scaled steepest descent.
                keep = ((trial - x) @ (score - g)) > 0
                previous = jax.lax.cond(keep, lambda: history, lambda: empty)
                step, updated = lbfgs.update(score, previous, trial)
                step = jnp.where(free, step, 0.0)
                ok = jnp.isfinite(step).all() & (score @ step > 0)
                return trial, value, score, step, jnp.ones_like(scale), updated, ok

            def backtrack():
                return x, f, g, direction, scale / 2, history, ~first & jnp.any(trial != x)

            result = jax.lax.cond(accept, update, backtrack)
            # A small score merely hands control to Newton. Its decrement
            # and curvature checks remain mandatory.
            running = result[-1] & (jnp.max(jnp.abs(result[2])) > tol)
            return i + 1, *result[:-1], running

        zero = jnp.zeros_like(q)
        start = (
            0,
            q,
            jnp.array(jnp.inf, q.dtype),
            zero,
            zero,
            jnp.array(1.0, q.dtype),
            empty,
            limit > 0,
        )
        state = jax.lax.while_loop(lambda a: (a[0] <= limit) & a[-1], advance, start)
        used = jnp.maximum(0, state[0] - 1)
        count, point, f, g, H = refine(state[1], data, free, tol, budget - used)
        return used + count, point, f, g, H

    return solve


def hybrid_minimizer(loss, *, score_tol=1e-7, maxiter=100, lbfgs_steps=8, memory=5):
    """Build a JIT-compatible minimizer for a scalar loss(q, data).

    Call the result with a nonempty float64 parameter vector and a data
    pytree. Failure returns a vector of NaNs. Forward and reverse derivatives
    with respect to data use implicit differentiation of a stationary interior
    solution. The starting point selects the local basin and has zero local
    derivative. Supply differentiable inputs explicitly through data.
    """
    if not callable(loss) or any(
        type(v) is not int or v <= 0 for v in (maxiter, lbfgs_steps, memory)
    ):
        raise ValueError("expected a loss and positive integer solver settings")
    if not math.isfinite(score_tol) or score_tol <= 0:
        raise ValueError("expected finite positive score_tol")

    def objective(q, data):
        value = loss(q, data)
        return value, value

    def gradient(q, data):
        g, f = jax.jacfwd(objective, has_aux=True)(q, data)
        return g, (f, g)

    solve = _hybrid(gradient, jax.jacfwd(gradient, has_aux=True), steps=lbfgs_steps, memory=memory)

    def checked(initial, data):
        if initial.ndim != 1 or initial.size == 0 or initial.dtype != jnp.float64:
            raise ValueError("enable JAX x64 and provide a nonempty float64 vector")
        _, x, f, g, H = solve(initial, data, jnp.ones_like(initial, dtype=bool), score_tol, maxiter)
        L = jnp.linalg.cholesky(H)
        z = jax.scipy.linalg.solve_triangular(L, g, lower=True)
        valid = (
            jnp.isfinite(f)
            & jnp.isfinite(x).all()
            & jnp.isfinite(L).all()
            & (jnp.max(abs(g)) <= score_tol)
            & (jnp.linalg.norm(z) <= score_tol)
        )
        return jnp.where(valid, x, jnp.nan), jnp.where(valid, L, jnp.nan)

    @jax.custom_jvp
    def minimum(initial, data):
        return checked(initial, data)[0]

    @minimum.defjvp
    def derivative(primals, tangents):
        start, data = primals
        x, L = checked(start, data)
        _, change = jax.jvp(lambda d: gradient(x, d)[0], (data,), (tangents[1],))
        return x, -jax.scipy.linalg.cho_solve((L, True), change)

    return jax.jit(minimum)
