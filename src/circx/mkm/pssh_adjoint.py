"""Fast PSSH solver inspired by optimistix patterns.

Key optimization: implicit differentiation via custom_vjp.
Forward pass: uses the ORIGINAL pssh.upd_xl and while_loop (same convergence behavior).
Backward pass: implicit function theorem -- one linear solve instead of
differentiating through all Newton iterations.
"""

from jax import numpy as jnp, jit, jacfwd, jacrev, custom_vjp
from jax.lax import while_loop, Precision
from functools import partial


def pssh_xl_adjoint(mkm, mparams, batch, max_iter=1000, atol=1e-8, rtol=1e-8, h=1., rcond=1e-36, second_order=False):
    """Drop-in replacement for pssh.pssh_xl with implicit differentiation.

    Forward pass: identical to original pssh_xl (same Newton iterations, same convergence).
    Backward pass: implicit function theorem (one linear solve, not unrolling).
    """
    xn = batch[0]
    theta = batch[-1]
    x = xn[:][mkm.pgl]
    xg = x[:mkm.nobs]
    xl0 = mkm.sxli(x[mkm.nobs:], mkm.Url.shape[1])

    # Build the custom_vjp solve for this specific set of non-diff args
    # All solver config (max_iter, atol, etc.) goes into closures -- only
    # differentiable args (mparams, xg, xl0, theta) are traced
    solve = _make_pssh_solve(mkm, atol, rtol, max_iter, h, rcond, second_order)
    xl_final = solve(mparams, xg, xl0, theta)

    x_full = jnp.concatenate((xg, mkm.sxl(xl_final)))
    rates_full = jnp.dot(mkm.M, mkm.r(mparams, [x_full, theta]), precision=Precision.HIGHEST)

    return {
        'x': x_full[mkm.pgli],
        'status': jnp.max(jnp.abs(mkm.pssh_res(mparams, xg, xl_final, theta))) > atol,
        'iterations': jnp.array(0),
        'residuals': mkm.pssh_res(mparams, xg, xl_final, theta),
        'rates': rates_full,
        'xl_': xl_final,
    }


def _make_pssh_solve(mkm, atol, rtol, max_iter, h, rcond, second_order):
    """Create a custom_vjp-wrapped solve with non-diff args in closure."""

    # The forward solve MUST call the original pssh_xl (which is JIT-compiled
    # with static_argnums). This ensures the while_loop executes identically.
    # We wrap it with custom_vjp only for the backward pass.

    @custom_vjp
    def solve(mparams, xg, xl0, theta):
        """Forward: call original pssh_xl (JIT-compiled, same convergence)."""
        # Reconstruct the batch format that pssh_xl expects
        x_full = jnp.concatenate((xg, xl0))
        # Undo the pgl permutation (pssh_xl applies it internally)
        x_unpermuted = x_full[mkm.pgli]
        result = mkm.pssh_xl(mparams, [x_unpermuted, theta],
                             max_iter=int(max_iter), atol=atol, rtol=rtol,
                             h=h, rcond=rcond, second_order=second_order)
        return result['xl_']

    def solve_fwd(mparams, xg, xl0, theta):
        xl_final = solve(mparams, xg, xl0, theta)
        return xl_final, (xl_final, mparams, xg, xl0, theta)

    def solve_bwd(res, g_xl):
        """Implicit function theorem backward pass.

        f(xl, params) = A @ r(xg, xl; params) = 0 at solution xl*.
        dxl/dparams = -(df/dxl)^{-1} @ df/dparams
        g_params = g_xl^T @ dxl/dparams = -lam^T @ df/dparams
        where (df/dxl)^T @ lam = dxl/dx... wait, need to be careful.

        Chain rule: dL/dparams = dL/dxl * dxl/dparams
        IFT: dxl/dparams = -(df/dxl)^+ @ df/dparams  (pseudoinverse for non-square)

        Adjoint form: solve (df/dxl)^T @ lam = g_xl_reduced, then g_params = -lam^T @ df/dparams
        """
        xl_final, mparams, xg, xl0, theta = res

        def f_res(xl, mp, xg_, th):
            return mkm.pssh_res(mp, xg_, xl, th, outter=True)

        # df/dxl: (n_A, n_surf) where n_A = rank(M_surface)
        J_xl = jacfwd(lambda xl: f_res(xl, mparams, xg, theta))(xl_final)

        if not mkm.fnormalized:
            from circx.mkm.pssh import _site_reduce_cols
            # Use the same per-pool coordinates for the Jacobian and cotangent.
            J_red = _site_reduce_cols(mkm, J_xl)
            g_red = _site_reduce_cols(mkm, g_xl[None, :])[0]

            # Solve adjoint: J_red^T @ lam = g_red
            lam = jnp.linalg.lstsq(J_red.T, g_red, rcond=1e-14)[0]  # (n_A,)
        else:
            lam = jnp.linalg.lstsq(J_xl.T, g_xl, rcond=1e-14)[0]

        # g_mparams = -lam^T @ df/dmparams
        # df/dmparams[0] is (n_A, n_params) for the logk array
        df_dmp0 = jacfwd(lambda mp0: f_res(xl_final, [mp0] + mparams[1:], xg, theta))(mparams[0])  # (n_A, n_params)
        g_mp0 = -lam @ df_dmp0  # (n_params,)
        g_mparams = [g_mp0] + [jnp.zeros_like(mp) for mp in mparams[1:]]

        # g_xg = -lam^T @ df/dxg
        df_dxg = jacfwd(lambda xg_: f_res(xl_final, mparams, xg_, theta))(xg)  # (n_A, n_gas)
        g_xg = -lam @ df_dxg  # (n_gas,)

        # g_xl0 = zeros (initial guess doesn't affect the solution at convergence)
        g_xl0 = jnp.zeros_like(xl0)

        # g_theta = -lam^T @ df/dtheta
        theta_f = jnp.float64(theta)
        df_dth = jacfwd(lambda th: f_res(xl_final, mparams, xg, th))(theta_f)  # (n_A,)
        g_theta = -jnp.dot(lam, df_dth)

        return (g_mparams, g_xg, g_xl0, g_theta)

    solve.defvjp(solve_fwd, solve_bwd)
    return solve
