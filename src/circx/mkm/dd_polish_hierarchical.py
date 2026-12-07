"""Hierarchical DD polish via K-tensor fast/slow decomposition.

Instead of DD-polishing M_surf @ r = 0 (where fast O(10^21) and slow O(1)
rates cancel catastrophically), we polish each hierarchy separately:

  Step 1: DD-polish K_fast residual → fast equilibrium (ads/des balance)
  Step 2: DD-polish K_slow residual → slow constraint in O(1) subspace

Each sub-problem is well-conditioned independently. The active set (which
species are zero) emerges from the fast equilibrium, not from a heuristic sweep.

Usage:
    from circx.mkm.dd_polish_hierarchical import dd_pssh_polish_hierarchical
    result = dd_pssh_polish_hierarchical(mkm, mparams, p_gas, theta, n_iter=4)
"""

import numpy as np
import jax.numpy as jnp

from circx.mkm.dd_arithmetic import dd_add, dd_mul, dd_exp, dd_log


def dd_pssh_polish_hierarchical(mkm, mparams, p_gas, theta_init, n_iter=4):
    """Hierarchical DD polish: fast then slow, each well-conditioned.

    The K-tensor split partitions reactions by type:
      - Fast: adsorption/desorption (gas species in stoichiometry)
      - Slow: surface-only reactions

    DD Newton on each block separately avoids the 10^21 cancellation
    that occurs when both contribute to M_surf @ r.
    """
    M = np.asarray(mkm.M, dtype=np.float64)
    logk = np.asarray(mparams[0], dtype=np.float64)
    p_gas = np.asarray(p_gas, dtype=np.float64)
    theta_init = np.asarray(theta_init, dtype=np.float64)

    nobs = mkm.nobs
    n_sp, n_rxn = M.shape
    n_surf = n_sp - nobs
    M_surf = M[nobs:]
    ro = -M * (M < 0)

    # Classify reactions: fast (ads/des) vs slow (surface-only)
    fast_mask = np.zeros(n_rxn, dtype=bool)
    for j in range(n_rxn // 2):
        if any(M[i, 2*j] != 0 for i in range(nobs)):
            fast_mask[2*j] = True
            fast_mask[2*j+1] = True
    slow_mask = ~fast_mask

    n_fast = int(fast_mask.sum())
    n_slow = int(slow_mask.sum())
    M_surf_fast = M_surf[:, fast_mask]
    M_surf_slow = M_surf[:, slow_mask]
    logk_fast = logk[fast_mask]
    logk_slow = logk[slow_mask]
    ro_fast = ro[:, fast_mask]
    ro_slow = ro[:, slow_mask]

    def _dd_rates_block(th_hi, th_lo, logk_blk, ro_blk, n_blk):
        """DD rates for one block (fast or slow)."""
        x_hi = np.concatenate([p_gas, th_hi])
        x_lo = np.concatenate([np.zeros(nobs), th_lo])

        logx_hi = np.zeros(n_sp)
        logx_lo = np.zeros(n_sp)
        for i in range(n_sp):
            xi = max(x_hi[i], 1e-300)
            lh, ll = dd_log(jnp.float64(xi))
            logx_hi[i], logx_lo[i] = float(lh), float(ll)
            if i >= nobs and x_lo[i] != 0:
                logx_lo[i] += x_lo[i] / xi

        r_hi = np.zeros(n_blk)
        r_lo = np.zeros(n_blk)
        for j in range(n_blk):
            lr_hi, lr_lo = float(logk_blk[j]), 0.0
            for i in range(n_sp):
                if ro_blk[i, j] > 0:
                    s = dd_add(jnp.float64(lr_hi), jnp.float64(lr_lo),
                               jnp.float64(ro_blk[i, j] * logx_hi[i]),
                               jnp.float64(ro_blk[i, j] * logx_lo[i]))
                    lr_hi, lr_lo = float(s[0]), float(s[1])
            rh, rl = dd_exp(jnp.float64(lr_hi), jnp.float64(lr_lo))
            r_hi[j], r_lo[j] = float(rh), float(rl)

        return r_hi, r_lo

    def _dd_residual_block(th_hi, th_lo, M_blk, logk_blk, ro_blk, n_blk):
        """DD M_surf_block @ r_block."""
        r_hi, r_lo = _dd_rates_block(th_hi, th_lo, logk_blk, ro_blk, n_blk)
        g = np.zeros(n_surf)
        for i in range(n_surf):
            s_hi, s_lo = 0.0, 0.0
            for j in range(n_blk):
                if M_blk[i, j] != 0:
                    t = dd_mul(jnp.float64(M_blk[i, j]), jnp.float64(0.0),
                               jnp.float64(r_hi[j]), jnp.float64(r_lo[j]))
                    s = dd_add(jnp.float64(s_hi), jnp.float64(s_lo), t[0], t[1])
                    s_hi, s_lo = float(s[0]), float(s[1])
            g[i] = s_hi + s_lo
        return g, r_hi, r_lo

    def _dd_residual_full(th_hi, th_lo):
        """Full DD M_surf @ r for comparison."""
        from circx.mkm.dd_polish import _dd_rates_and_residual
        return _dd_rates_and_residual(M_surf, ro, logk, p_gas, th_hi, th_lo,
                                       nobs, n_sp, n_rxn, n_surf)

    def _newton_step(th_hi, th_lo, M_blk, logk_blk, ro_blk, n_blk):
        """One Newton step on a block's residual."""
        g, r_hi, r_lo = _dd_residual_block(th_hi, th_lo, M_blk, logk_blk, ro_blk, n_blk)
        r_f = r_hi + r_lo

        J = np.zeros((n_surf, n_surf))
        for k in range(n_surf):
            thk = max(float(th_hi[k]), 1e-300)
            J[:, k] = M_blk @ (r_f * ro_blk[nobs + k] / thk)

        J_red = J[:, :-1] - J[:, -1:]
        J_red = np.nan_to_num(J_red, nan=0.0, posinf=1e30, neginf=-1e30)
        dth_red, _, _, _ = np.linalg.lstsq(J_red, -g, rcond=None)

        # Iterative refinement
        for _ in range(2):
            r_resid = -g - J_red @ dth_red
            corr, _, _, _ = np.linalg.lstsq(J_red, r_resid, rcond=None)
            dth_red = dth_red + corr

        dth = np.zeros(n_surf)
        dth[:-1] = dth_red
        dth[-1] = -np.sum(dth_red)
        return g, dth

    # ── Phase 1: Active-set cleanup (same as flat DD) ──
    th_hi = theta_init.copy()
    th_lo = np.zeros(n_surf)
    g_full, _, _ = _dd_residual_full(th_hi, th_lo)
    pv_base = float(np.max(np.abs(g_full)))

    dom = np.argmax(th_hi)
    for k in np.argsort(th_hi):
        if k == dom or th_hi[k] == 0.0 or th_hi[k] > 1e-6:
            continue
        try_hi = th_hi.copy(); try_lo = th_lo.copy()
        saved = try_hi[k]; try_hi[dom] += saved
        try_hi[k] = 0.0; try_lo[k] = 0.0
        g_try, _, _ = _dd_residual_full(try_hi, try_lo)
        pv_try = float(np.max(np.abs(g_try)))
        if pv_try <= pv_base:
            th_hi = try_hi; th_lo = try_lo; pv_base = pv_try

    frozen = (th_hi == 0.0)

    # ── Phase 2: Hierarchical DD Newton ──
    residuals_fast = []
    residuals_slow = []
    residuals_full = []

    for it in range(n_iter):
        # Step 2a: Newton on FAST block
        g_fast, dth_fast = _newton_step(th_hi, th_lo, M_surf_fast,
                                         logk_fast, ro_fast, n_fast)
        pv_fast = float(np.max(np.abs(g_fast)))
        residuals_fast.append(pv_fast)

        dth_fast[frozen] = 0.0
        # Line search on fast
        alpha = 1.0
        for _ in range(5):
            try_hi = th_hi + alpha * dth_fast
            if np.all(try_hi[~frozen] > 0):
                g_try, _, _ = _dd_residual_block(try_hi, th_lo, M_surf_fast,
                                                  logk_fast, ro_fast, n_fast)
                if np.max(np.abs(g_try)) < pv_fast:
                    break
            alpha *= 0.5
        th_hi = th_hi + alpha * dth_fast
        th_hi = np.maximum(th_hi, np.where(frozen, 0.0, 1e-20))

        # Step 2b: Newton on SLOW block
        g_slow, dth_slow = _newton_step(th_hi, th_lo, M_surf_slow,
                                         logk_slow, ro_slow, n_slow)
        pv_slow = float(np.max(np.abs(g_slow)))
        residuals_slow.append(pv_slow)

        dth_slow[frozen] = 0.0
        alpha = 1.0
        for _ in range(5):
            try_hi = th_hi + alpha * dth_slow
            if np.all(try_hi[~frozen] > 0):
                g_try, _, _ = _dd_residual_block(try_hi, th_lo, M_surf_slow,
                                                  logk_slow, ro_slow, n_slow)
                if np.max(np.abs(g_try)) < pv_slow:
                    break
            alpha *= 0.5
        th_hi = th_hi + alpha * dth_slow
        th_hi = np.maximum(th_hi, np.where(frozen, 0.0, 1e-20))

        # Evaluate full residual
        g_full, _, _ = _dd_residual_full(th_hi, th_lo)
        pv_full = float(np.max(np.abs(g_full)))
        residuals_full.append(pv_full)

    # Final evaluation
    g_final, _, _ = _dd_residual_full(th_hi, th_lo)
    pssh_dd = float(np.max(np.abs(g_final)))

    x = np.concatenate([p_gas, th_hi])
    r_f64 = np.array(mkm.r(mparams, [jnp.array(x)]))
    pssh_f64 = float(np.max(np.abs(M_surf @ r_f64)))

    return {
        'theta': th_hi,
        'theta_lo': th_lo,
        'pssh': pssh_dd,
        'pssh_f64': pssh_f64,
        'residuals_fast': residuals_fast,
        'residuals_slow': residuals_slow,
        'residuals_full': residuals_full,
        'n_fast_rxn': n_fast,
        'n_slow_rxn': n_slow,
    }
