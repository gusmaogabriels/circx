"""General-purpose CSP integrator for arbitrary stiff ODEs.

Implements the Lam-Goussis (1994) CSP method:
  1. Eigendecompose J = df/dy at each step
  2. Soft-split fast/slow modes by |λ| vs 1/h
  3. Newton project onto slow manifold: a_fast · f(y) = 0
  4. Heun predictor-corrector on projected dynamics
  5. lax.scan for the full trajectory

No stoichiometric matrix required. Works with any f(y).
Uses soft mode-weighting for JIT-compatible fast/slow split
(no dynamic shapes in lax.scan).

Usage:
    from circx.core.csp_integrator import solve
    result = solve(f, y0, t0=0, t1=20, budget=500)
"""

import time
import numpy as np

import jax
import jax.numpy as jnp
from jax import jit, jacrev
from jax.lax import scan, cond, Precision
from jax.nn import sigmoid
from functools import partial


def csp_eig_split(J, h, beta=20.0):
    """Eigendecompose J, compute soft fast/slow weights.

    Args:
        J: (n, n) Jacobian matrix
        h: current step size
        beta: sigmoid steepness for soft split

    Returns:
        L_real: (n, n) real part of left eigenvectors (rows)
        w: (n,) soft weights — w_i → 1 for fast, w_i → 0 for slow
        lam: (n,) eigenvalues (complex)
    """
    lam, P = jnp.linalg.eig(J)
    # Left eigenvectors: L = P^{-T} (rows of L are left eigenvectors)
    L = jnp.linalg.solve(P.T, jnp.eye(J.shape[0], dtype=P.dtype)).T
    # Soft weight: sigmoid(beta * log(|λ| * h))
    # When |λ| * h >> 1: fast mode (w → 1)
    # When |λ| * h << 1: slow mode (w → 0)
    mag = jnp.abs(lam)
    log_ratio = jnp.log(jnp.maximum(mag * h, 1e-300))
    w = sigmoid(beta * log_ratio)
    return jnp.real(L), w, lam


def _csp_newton_step(f_fn, J_fn, y, h, beta):
    """Single Newton step projecting y onto the CSP slow manifold.

    Constraint: a_fast · f(y) = 0 for all fast modes (weighted).
    Newton system: (A_w @ J) @ dy = -(A_w @ f)
    where A_w = diag(w) @ L (weighted left eigenvectors).
    """
    f_val = f_fn(y)
    J = J_fn(y)
    L, w, _ = csp_eig_split(J, h, beta)
    n = y.shape[0]

    # Weighted constraint: g_i = w_i * (L[i,:] · f)
    Lf = L @ f_val  # (n,) projections of f onto each mode
    g = w * Lf       # weighted residual

    # Jacobian of constraint: G = diag(w) @ L @ J
    G = (w[:, None] * L) @ J  # (n, n)

    # Regularised Newton: dy = -lstsq(G, g)
    dy = -jnp.linalg.lstsq(G, g, rcond=1e-20)[0]
    return y + dy


def _csp_newton_solve(f_fn, J_fn, y, h, beta, n_iter):
    """Newton iteration to project y onto CSP manifold. n_iter steps."""
    def body(y_k, _):
        y_new = _csp_newton_step(f_fn, J_fn, y_k, h, beta)
        return y_new, None
    y_csp, _ = scan(body, y, jnp.arange(n_iter))
    return y_csp


def _csp_residual(f_fn, J_fn, y, h, beta):
    """CSP manifold residual: max|w_i * (L[i,:] · f(y))|."""
    f_val = f_fn(y)
    J = J_fn(y)
    L, w, _ = csp_eig_split(J, h, beta)
    Lf = L @ f_val
    return jnp.max(jnp.abs(w * Lf))


def solve(f, y0, t0=0.0, t1=1.0, h_init=None, beta=20.0, budget=500,
          n_csp_iter=3, J_fn=None, max_dx=0.1, constraint_fn=None):
    """Integrate a stiff ODE via general CSP decomposition.

    Args:
        f: callable y -> dy/dt, must be JIT-compatible
        y0: (n,) initial state (numpy or jax array)
        t0, t1: integration interval
        h_init: initial step size (default: (t1-t0)/budget)
        beta: sigmoid steepness for fast/slow split (default 20)
        budget: max scan steps
        n_csp_iter: Newton iterations per CSP projection (default 3)
        J_fn: optional callable y -> Jacobian (default: jacrev(f))
        max_dx: max state change per step (timescale limiter)
        constraint_fn: optional callable(y) -> float for tracking

    Returns:
        dict with t, y, wall_time_ms, csp_residual, constraint_violation
    """
    y0_jnp = jnp.array(y0, dtype=jnp.float64)
    n = y0_jnp.shape[0]
    t0, t1 = float(t0), float(t1)

    if J_fn is None:
        J_fn = jit(jacrev(f))

    if h_init is None:
        h_init = (t1 - t0) / budget

    @partial(jit, static_argnums=())
    def _scan_solve():
        def _active(args):
            y, t, h = args

            # CSP project current state onto slow manifold
            y_csp = _csp_newton_solve(f, J_fn, y, h, beta, n_csp_iter)

            # Evaluate rates on the manifold
            f1 = f(y_csp)

            # Timescale-limited step size
            tau = max_dx / (jnp.max(jnp.abs(f1)) + 1e-30)
            tau = jnp.clip(tau, 1e-15, t1 - t)
            h_use = jnp.minimum(tau, h * 2.0)
            h_use = jnp.clip(h_use, 1e-15, t1 - t)

            # Euler predict
            y_pred = y_csp + h_use * f1

            # CSP project predicted state
            y_pred_csp = _csp_newton_solve(f, J_fn, y_pred, h_use, beta, n_csp_iter)

            # Corrector rates
            f2 = f(y_pred_csp)

            # Heun average
            y_new = y_csp + 0.5 * h_use * (f1 + f2)

            # Final CSP projection
            y_final = _csp_newton_solve(f, J_fn, y_new, h_use, beta, n_csp_iter)

            # CSP residual
            resid = _csp_residual(f, J_fn, y_final, h_use, beta)

            return y_final, t + h_use, h_use, resid

        def _noop(args):
            y, t, h = args
            return y, t, h, jnp.float64(0.0)

        def step(carry, _):
            y, t, h, n_saved, ts_buf, ys_buf, res_buf = carry
            finished = t >= t1 - 1e-15
            y_new, t_new, h_new, resid = cond(
                finished, _noop, _active, (y, t, h))

            should_save = ~finished
            ts_buf = ts_buf.at[n_saved].set(
                jnp.where(should_save, t_new, ts_buf[n_saved]))
            ys_buf = ys_buf.at[n_saved].set(
                jnp.where(should_save, y_new, ys_buf[n_saved]))
            res_buf = res_buf.at[n_saved].set(
                jnp.where(should_save, resid, res_buf[n_saved]))
            n_saved = n_saved + should_save.astype(jnp.int32)

            return (y_new, t_new, h_new, n_saved, ts_buf, ys_buf, res_buf), None

        n_save = budget + 2
        ts_buf = jnp.zeros(n_save)
        ys_buf = jnp.zeros((n_save, n))
        res_buf = jnp.zeros(n_save)
        ts_buf = ts_buf.at[0].set(jnp.float64(t0))
        ys_buf = ys_buf.at[0].set(y0_jnp)

        carry0 = (y0_jnp, jnp.float64(t0), jnp.float64(h_init),
                   jnp.int32(1), ts_buf, ys_buf, res_buf)
        carry_f, _ = scan(step, carry0, jnp.arange(budget))
        _, _, _, n_saved, ts_buf, ys_buf, res_buf = carry_f
        return ts_buf, ys_buf, res_buf, n_saved

    # Timing: 3 warmup + 7 timed
    for _ in range(3):
        out = _scan_solve()
        jax.block_until_ready(out)
    times = []
    for _ in range(7):
        t_start = time.perf_counter()
        out = _scan_solve()
        jax.block_until_ready(out)
        times.append((time.perf_counter() - t_start) * 1e3)
    wall_ms = float(np.median(times))

    ts, ys, res, n_saved = out
    n = int(n_saved)
    ts_np = np.array(ts[:n])
    ys_np = np.array(ys[:n])
    res_np = np.array(res[:n])

    if constraint_fn is not None:
        cv = np.array([constraint_fn(ys_np[i]) for i in range(n)])
    else:
        cv = res_np

    return {
        't': ts_np,
        'y': ys_np,
        'wall_time_ms': wall_ms,
        'csp_residual': res_np,
        'constraint_violation': cv,
        'n_steps': n,
    }
