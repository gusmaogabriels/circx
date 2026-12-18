"""Fixed-shape kernels for a batch of independent fits to the same experiment."""

import jax
import jax.numpy as jnp


@jax.jit
def information(mean_jac, covariance, cov_jac):
    """Whiten mean and covariance derivatives without forming a Gram matrix."""
    L = jnp.linalg.cholesky(covariance)
    W = jax.scipy.linalg.solve_triangular(L, jnp.eye(len(L)), lower=True)
    A = jnp.einsum("ab,nbk->nak", W, mean_jac)
    B = jnp.einsum("ab,bck,dc->adk", W, cov_jac, W)
    p = mean_jac.shape[-1]
    return jnp.vstack((A.reshape(-1, p), jnp.sqrt(len(A) / 2.0) * B.reshape(-1, p)))


@jax.jit
def target_covariance(H, A, D):
    """Full-rank shortcut, used only after the host rank and score checks."""
    L = jnp.linalg.cholesky(H)
    obs = jax.scipy.linalg.solve_triangular(L, D.T, lower=True).T
    _, s, vt = jnp.linalg.svd(A, full_matrices=False)
    exp = (D @ vt.T) / s
    return obs @ obs.T, exp @ exp.T


def newton(terms):
    """Damped local Newton solve. Fixed profile coordinates have zero step.

    Keep the full state shape across profiles. A rejected proposal halves the
    step length. Count every proposal against the budget. The host verifies
    stationarity and curvature again on the free coordinates before use.
    """

    @jax.jit
    def solve(q, obs, free, tol, budget):
        def advance(state):
            i, x, f, g, H, step, scale, _ = state
            # Include the initial evaluation in the loop. The differentiated
            # trajectory then appears once in the compiled program, and the
            # accepted curvature can be reused for the host checks.
            first = i == 0
            trial = jnp.where(free, x - scale * step, x)
            curvature, (value, gradient) = terms(trial, obs)
            valid = (
                jnp.isfinite(value) & jnp.isfinite(curvature).all() & jnp.isfinite(gradient).all()
            )
            score = jnp.where(free, gradient, 0.0)
            matrix = jnp.where(free[:, None] & free[None, :], curvature, 0.0)
            matrix = matrix + jnp.diag((~free).astype(q.dtype))
            L = jnp.linalg.cholesky(matrix)
            z = jax.scipy.linalg.solve_triangular(L, score, lower=True)
            delta = jax.scipy.linalg.solve_triangular(L.T, z, lower=False)
            decrement = jnp.linalg.norm(z)
            valid &= jnp.isfinite(decrement) & jnp.isfinite(delta).all()
            slack = 64 * jnp.finfo(q.dtype).eps * jnp.maximum(1.0, jnp.abs(f))
            expected = scale * (g @ step)
            progress = (value < f) & (value <= f - 1e-4 * expected)
            polished = (
                (expected <= slack) & (value <= f + slack) & (jnp.max(abs(score)) < jnp.max(abs(g)))
            )
            accept = valid & (first | progress | polished)
            done = (jnp.max(abs(score)) <= tol) & (decrement <= tol)
            running = jnp.where(first, valid & ~done, ~(accept & done) & jnp.any(trial != x))

            def take(a, b):
                return jnp.where(accept, a, b)

            return (
                i + 1,
                take(trial, x),
                take(value, f),
                take(score, g),
                take(curvature, H),
                take(delta, step),
                take(1.0, scale * 0.5),
                running,
            )

        zeros = jnp.zeros_like(q)
        state = (
            0,
            q,
            jnp.array(jnp.inf, q.dtype),
            zeros,
            jnp.outer(zeros, zeros),
            zeros,
            1.0,
            True,
        )
        result = jax.lax.while_loop(lambda a: (a[0] <= budget) & a[-1], advance, state)
        return result[0] - 1, *result[1:5]

    return solve
