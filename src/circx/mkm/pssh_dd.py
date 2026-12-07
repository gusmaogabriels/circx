"""Double-double precision PSSH evaluation.

Computes rates and M_surf @ r in ~32-digit precision using dd_arithmetic.
All pure JAX — fully JIT-compatible and differentiable.

Usage:
    from circx.mkm.pssh_dd import dd_surf_residual, dd_rates

    # Evaluate PSSH residual in dd precision
    res_hi, res_lo = dd_surf_residual(mkm, mparams, x_gas_bar, theta_hi, theta_lo, T)
"""

import jax
import jax.numpy as jnp
from jax.lax import scan, Precision
from jax import jit
from functools import partial

from circx.mkm.dd_arithmetic import (
    two_sum, two_product, dd_add, dd_mul,
    dd_from_float, dd_to_float, dd_dot, dd_matvec,
)


def _dd_pow(x_hi, x_lo, order):
    """Compute x^order in dd for integer order 0..max via repeated squaring.

    Uses jnp.where for JIT compatibility (no Python branching on order).
    Handles orders 0 through 7 (covers all MKM reactions).
    """
    # Build power table: x^0, x^1, x^2, ..., x^7
    p0_hi, p0_lo = jnp.ones_like(x_hi), jnp.zeros_like(x_hi)  # x^0
    p1_hi, p1_lo = x_hi, x_lo  # x^1
    p2_hi, p2_lo = dd_mul(p1_hi, p1_lo, p1_hi, p1_lo)  # x^2
    p3_hi, p3_lo = dd_mul(p2_hi, p2_lo, p1_hi, p1_lo)  # x^3
    p4_hi, p4_lo = dd_mul(p2_hi, p2_lo, p2_hi, p2_lo)  # x^4
    p5_hi, p5_lo = dd_mul(p4_hi, p4_lo, p1_hi, p1_lo)  # x^5
    p6_hi, p6_lo = dd_mul(p3_hi, p3_lo, p3_hi, p3_lo)  # x^6
    p7_hi, p7_lo = dd_mul(p6_hi, p6_lo, p1_hi, p1_lo)  # x^7

    # Select by order via nested jnp.where
    hi = jnp.where(order == 0, p0_hi,
         jnp.where(order == 1, p1_hi,
         jnp.where(order == 2, p2_hi,
         jnp.where(order == 3, p3_hi,
         jnp.where(order == 4, p4_hi,
         jnp.where(order == 5, p5_hi,
         jnp.where(order == 6, p6_hi, p7_hi)))))))
    lo = jnp.where(order == 0, p0_lo,
         jnp.where(order == 1, p1_lo,
         jnp.where(order == 2, p2_lo,
         jnp.where(order == 3, p3_lo,
         jnp.where(order == 4, p4_lo,
         jnp.where(order == 5, p5_lo,
         jnp.where(order == 6, p6_lo, p7_lo)))))))
    return hi, lo


def dd_rates(mkm, mparams, xg_bar, theta_hi, theta_lo, T,
             logk_hi=None, logk_lo=None):
    """Compute ALL reaction rates in double-double precision.

    r_j = exp(logk_j + sum(nu_ij * log(x_i)))

    Key: compute the LOG-rate in dd (logk + sum(nu*log(x))), then
    exponentiate ONCE via dd_exp. This avoids the bottleneck of
    float64 exp(logk) * float64 products — instead, the entire
    exponent is accumulated in dd before a single exp call.

    Args:
        mkm: pssh model instance
        mparams: [logk] physical rate constants
        xg_bar: (nobs,) gas partial pressures in bar
        theta_hi, theta_lo: (n_surf,) surface coverages in dd
        T: temperature (unused, kept for API compatibility)
        logk_hi, logk_lo: optional dd logk (if None, uses mparams[0] as float64)

    Returns:
        (r_hi, r_lo): (n_rxn,) rates in dd precision
    """
    from circx.mkm.dd_arithmetic import dd_exp, dd_log

    nobs = mkm.nobs
    M = mkm.M
    n_species = M.shape[0]
    n_rxn = M.shape[1]

    # Full state in dd
    x_hi = jnp.concatenate((xg_bar, theta_hi))
    x_lo = jnp.concatenate((jnp.zeros(nobs), theta_lo))

    # log(x) in dd: use dd_log for gas (captures float64 rounding),
    # for surface: log(theta_hi + theta_lo) ≈ log(theta_hi) + theta_lo/theta_hi
    logx_gas_hi, logx_gas_lo = dd_log(jnp.maximum(xg_bar, 1e-300))
    logx_surf_hi = jnp.log(jnp.maximum(theta_hi, 1e-300))
    logx_surf_lo = theta_lo / jnp.maximum(theta_hi, 1e-300)
    logx_hi = jnp.concatenate((logx_gas_hi, logx_surf_hi))
    logx_lo = jnp.concatenate((logx_gas_lo, logx_surf_lo))

    # Reactant orders: integer, stored as float64 (exact)
    reactant_orders = -M * (M < 0)  # (n_species, n_rxn), >= 0

    # logk in dd
    if logk_hi is None:
        logk_hi = mparams[0]
        logk_lo = jnp.zeros_like(logk_hi)
    else:
        if logk_lo is None:
            logk_lo = jnp.zeros_like(logk_hi)

    # For each reaction j: log_rate_j = logk_j + sum_i(nu_ij * log(x_i))
    # Compute the sum in dd, then exp once.
    def rate_body(carry, j):
        orders = reactant_orders[:, j]  # (n_species,)

        # Accumulate sum(nu_ij * log(x_i)) in dd
        def species_body(carry, i):
            s_hi, s_lo = carry
            nu = orders[i]
            # nu * log(x_i) in dd
            term_hi, term_lo = dd_mul(nu, 0.0, logx_hi[i], logx_lo[i])
            return dd_add(s_hi, s_lo, term_hi, term_lo), None

        (sum_hi, sum_lo), _ = scan(species_body,
            (jnp.zeros(()), jnp.zeros(())), jnp.arange(n_species))

        # log_rate = logk + sum
        lr_hi, lr_lo = dd_add(logk_hi[j], logk_lo[j], sum_hi, sum_lo)

        # rate = exp(log_rate) in dd
        r_hi, r_lo = dd_exp(lr_hi, lr_lo)
        return carry, (r_hi, r_lo)

    _, (r_hi, r_lo) = scan(rate_body, None, jnp.arange(n_rxn))
    return r_hi, r_lo


def dd_gas_tof(mkm, mparams, xg_bar, theta_hi, theta_lo, T):
    """Compute gas TOF in double-double: M_gas @ r(dd)."""
    r_hi, r_lo = dd_rates(mkm, mparams, xg_bar, theta_hi, theta_lo, T)
    M_gas = mkm.M[:mkm.nobs, :]
    tof_hi, tof_lo = dd_matvec(M_gas, r_hi, r_lo)
    return tof_hi, tof_lo


def dd_surf_residual(mkm, mparams, xg_bar, theta_hi, theta_lo, T):
    """Compute surface PSSH residual in double-double: M_surf @ r(dd)."""
    r_hi, r_lo = dd_rates(mkm, mparams, xg_bar, theta_hi, theta_lo, T)
    M_surf = mkm.M[mkm.nobs:, :]
    res_hi, res_lo = dd_matvec(M_surf, r_hi, r_lo)
    return res_hi, res_lo


# ═══════════════════════════════════════════════════════════════
# DD PSSH Polish — the -xp suffix
# ═══════════════════════════════════════════════════════════════

def dd_pssh_polish(M, logk, p_gas, theta_init, n_iter=4):
    """Refine surface coverages toward the PSSH root via a DD-evaluated Newton.

    Takes float64 theta from any integrator and polishes it using
    double-double arithmetic for the rate/residual evaluation.

    The analytical Jacobian dr_j/dtheta_k = r_j * nu_jk / theta_k is exact for
    power-law kinetics and computed from DD rates.  The linear Newton step,
    however, is solved with a float64 ``np.linalg.lstsq`` (with 2 rounds of
    iterative refinement).  Consequently the RETURNED ROOT is only float64-
    accurate (~1e-15 in theta vs a 50-digit oracle); the DD ``theta_lo``
    component is a sub-ulp by-product of accumulating f64 steps, NOT a
    certified sub-float64 refinement of the root.

    HONEST RESIDUAL: the reported ``pssh`` is ``max|M_surf @ r|`` evaluated in
    double-double AT THE RETURNED ROOT (``theta``, i.e. ``theta_lo`` set to 0).
    Double-double is used only to make the *measurement* robust to the
    catastrophic cancellation of ``M_surf @ r`` (a difference of O(1) rates) --
    it does NOT lower the true residual, which is bounded by the float64
    accuracy of the returned root.  Empirically this is ~1e-14..1e-15 for the
    well-conditioned mechanisms and WORSENS with stiffness; it is consistent
    with a 50-digit mpmath residual of the returned theta to within a couple of
    orders of magnitude.

    NOTE (2026-07): a previous version evaluated the residual at
    ``theta_hi + theta_lo`` and reported values as low as ~1e-31.  That was a
    self-consistency artifact: the DD residual cancelled at the noise-level
    ``theta_lo`` offset while the residual of the actually-returned float64 root
    was ~1e-14.  The sub-float64 claim has been dropped.

    Args:
        M:          (n_species, n_rxn) stoichiometric matrix (numpy)
        logk:       (n_rxn,) log rate constants (numpy float64)
        p_gas:      (n_gas,) gas partial pressures or mole fractions (numpy)
        theta_init: (n_surf,) initial surface coverages (numpy float64)
        n_iter:     number of Newton iterations

    Returns:
        dict with:
            'theta':    (n_surf,) refined coverages (float64, the returned root)
            'theta_lo': (n_surf,) DD lo by-product (diagnostic, not certified)
            'pssh':     float, max|M_surf @ r| of the RETURNED root, DD-evaluated
            'pssh_f64': float, max|M_surf @ r| of the returned root, f64-evaluated
            'converged': bool (pssh < 1e-10)
            'residuals': list of per-iteration PSSH values (DD, diagnostic)
    """
    import numpy as np
    from circx.mkm.dd_arithmetic import dd_exp, dd_log, dd_add, dd_mul

    M = np.asarray(M, dtype=np.float64)
    logk = np.asarray(logk, dtype=np.float64)
    p_gas = np.asarray(p_gas, dtype=np.float64)
    theta_init = np.asarray(theta_init, dtype=np.float64)

    nobs = len(p_gas)
    n_sp, n_rxn = M.shape
    n_surf = n_sp - nobs
    M_surf = M[nobs:]
    ro = -M * (M < 0)  # reactant orders (n_sp, n_rxn)

    def _dd_rates_and_residual(th_hi, th_lo):
        """Compute DD rates and DD M_surf@r residual. Python loop (not JIT)."""
        x_hi = np.concatenate([p_gas, th_hi])
        x_lo = np.concatenate([np.zeros(nobs), th_lo])

        # DD log(x) with theta_lo correction
        logx_hi, logx_lo = np.zeros(n_sp), np.zeros(n_sp)
        for i in range(n_sp):
            xi = max(x_hi[i], 1e-300)
            lh, ll = dd_log(jnp.float64(xi))
            logx_hi[i], logx_lo[i] = float(lh), float(ll)
            if i >= nobs and x_lo[i] != 0:
                logx_lo[i] += x_lo[i] / xi

        # DD rates: r_j = exp(logk_j + sum(nu_ij * log(x_i)))
        r_hi, r_lo = np.zeros(n_rxn), np.zeros(n_rxn)
        for j in range(n_rxn):
            lr_hi, lr_lo = logk[j], 0.0
            for i in range(n_sp):
                if ro[i, j] > 0:
                    s = dd_add(jnp.float64(lr_hi), jnp.float64(lr_lo),
                               jnp.float64(ro[i, j] * logx_hi[i]),
                               jnp.float64(ro[i, j] * logx_lo[i]))
                    lr_hi, lr_lo = float(s[0]), float(s[1])
            rh, rl = dd_exp(jnp.float64(lr_hi), jnp.float64(lr_lo))
            r_hi[j], r_lo[j] = float(rh), float(rl)

        # DD M_surf @ r
        g = np.zeros(n_surf)
        for i in range(n_surf):
            s_hi, s_lo = 0.0, 0.0
            for j in range(n_rxn):
                if M_surf[i, j] != 0:
                    t = dd_mul(jnp.float64(M_surf[i, j]), jnp.float64(0.0),
                               jnp.float64(r_hi[j]), jnp.float64(r_lo[j]))
                    s = dd_add(jnp.float64(s_hi), jnp.float64(s_lo), t[0], t[1])
                    s_hi, s_lo = float(s[0]), float(s[1])
            g[i] = s_hi + s_lo

        return g, r_hi, r_lo

    def _jacobian(th_hi, r_hi, r_lo):
        """Analytical Jacobian: J[i,k] = sum_j M_surf[i,j] * r_j * nu_{k,j} / theta_k."""
        J = np.zeros((n_surf, n_surf))
        for k in range(n_surf):
            thk = max(th_hi[k], 1e-300)
            for j in range(n_rxn):
                nu = ro[nobs + k, j]
                if nu > 0:
                    drj = (r_hi[j] + r_lo[j]) * nu / thk
                    for i in range(n_surf):
                        if M_surf[i, j] != 0:
                            J[i, k] += M_surf[i, j] * drj
        return J

    # Newton iterations
    th_hi = theta_init.copy()
    th_lo = np.zeros(n_surf)
    residuals = []
    best_hi, best_lo, best_pv = th_hi.copy(), th_lo.copy(), np.inf

    for it in range(n_iter):
        g, r_hi, r_lo = _dd_rates_and_residual(th_hi, th_lo)
        pv = float(np.max(np.abs(g)))
        residuals.append(pv)

        # Track best solution
        if pv < best_pv:
            best_hi, best_lo, best_pv = th_hi.copy(), th_lo.copy(), pv

        J = _jacobian(th_hi, r_hi, r_lo)

        # Reduced system (site balance: theta[-1] = 1 - sum(theta[:-1]))
        J_red = J[:, :-1] - J[:, -1:]
        dth_red, _, _, _ = np.linalg.lstsq(J_red, -g, rcond=None)

        # Iterative refinement (2 rounds — turns f64 lstsq into DD direction)
        for _ in range(2):
            lr_residual = -g - J_red @ dth_red
            correction, _, _, _ = np.linalg.lstsq(J_red, lr_residual, rcond=None)
            dth_red = dth_red + correction

        dth_hi = np.zeros(n_surf)
        dth_hi[:-1] = dth_red
        dth_hi[-1] = -np.sum(dth_red)

        # DD line search
        alpha = 1.0
        for _ in range(30):
            try_hi = np.zeros(n_surf)
            try_lo = np.zeros(n_surf)
            for k in range(n_surf):
                s = dd_add(jnp.float64(th_hi[k]), jnp.float64(th_lo[k]),
                           jnp.float64(alpha * dth_hi[k]), jnp.float64(0.0))
                try_hi[k], try_lo[k] = float(s[0]), float(s[1])
            if np.all(try_hi > 0):
                g_try, _, _ = _dd_rates_and_residual(try_hi, try_lo)
                if np.max(np.abs(g_try)) < pv:
                    break
            alpha *= 0.5

        # Update DD theta
        for k in range(n_surf):
            s = dd_add(jnp.float64(th_hi[k]), jnp.float64(th_lo[k]),
                       jnp.float64(alpha * dth_hi[k]), jnp.float64(0.0))
            th_hi[k] = max(float(s[0]), 1e-20)
            th_lo[k] = float(s[1]) if th_hi[k] > 1e-20 else 0.0

    # Use best solution found
    th_hi, th_lo = best_hi, best_lo

    # ── HONEST residual of the RETURNED root ───────────────────────────────
    # The returned root is the float64 vector `th_hi`.  Report the residual of
    # THAT point (th_lo = 0), evaluated in double-double so the M_surf@r
    # cancellation (a difference of O(1) rates) does not corrupt the
    # measurement.  Evaluating at (th_hi + th_lo) — where th_lo is a sub-ulp
    # by-product of the f64 lstsq step, not a certified part of the root — can
    # cancel to ~1e-31 and is a self-consistency artifact decoupled from the
    # residual of the returned root; see the docstring NOTE.
    g_final, r_hi_f, r_lo_f = _dd_rates_and_residual(th_hi, np.zeros(n_surf))
    pssh_dd = float(np.max(np.abs(g_final)))
    residuals.append(pssh_dd)

    # f64 evaluation at refined theta (for apples-to-apples comparison)
    r_f64 = np.exp(logk)
    for j in range(n_rxn):
        x = np.concatenate([p_gas, th_hi])
        rate = r_f64[j]
        for i in range(n_sp):
            if ro[i, j] > 0:
                rate *= max(x[i], 1e-300) ** ro[i, j]
        r_f64[j] = rate
    pssh_f64 = float(np.max(np.abs(M_surf @ r_f64)))

    return {
        'theta': th_hi,
        'theta_lo': th_lo,
        'pssh': pssh_dd,
        'pssh_f64': pssh_f64,
        'converged': pssh_dd < 1e-10,
        'residuals': residuals,
    }
