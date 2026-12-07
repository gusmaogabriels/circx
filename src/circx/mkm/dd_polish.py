"""Double-double PSSH polish — the -xp suffix.

Python-loop DD accumulation for full ~32-digit precision.
Active-set cleanup + DD Newton for universal PSSH improvement.

Usage:
    from circx.mkm.dd_polish import dd_pssh_polish
    result = dd_pssh_polish(mkm, mparams, p_gas, theta, n_iter=4)
"""

import numpy as np
import jax.numpy as jnp

from circx.mkm.dd_arithmetic import dd_add, dd_mul, dd_exp, dd_log


def _dd_rates_and_residual(M_surf, ro, logk, p_gas, th_hi, th_lo, nobs, n_sp, n_rxn, n_surf):
    """Full DD rates and DD M_surf@r. Python-loop for max precision."""
    x_hi = np.concatenate([p_gas, th_hi])
    x_lo = np.concatenate([np.zeros(nobs), th_lo])

    # DD log(x) with theta_lo correction
    logx_hi = np.zeros(n_sp)
    logx_lo = np.zeros(n_sp)
    for i in range(n_sp):
        xi = max(x_hi[i], 1e-300)
        lh, ll = dd_log(jnp.float64(xi))
        logx_hi[i], logx_lo[i] = float(lh), float(ll)
        if i >= nobs and x_lo[i] != 0:
            logx_lo[i] += x_lo[i] / xi

    # DD rates: r_j = exp(logk_j + sum(nu_ij * log(x_i)))
    r_hi = np.zeros(n_rxn)
    r_lo = np.zeros(n_rxn)
    for j in range(n_rxn):
        lr_hi, lr_lo = float(logk[j]), 0.0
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


def dd_pssh_polish(mkm, mparams, p_gas, theta_init, n_iter=4):
    """Refine surface coverages via DD Newton on M_surf @ r = 0.

    Two-phase approach:
    Phase 1 — Active-set cleanup: sweep species from smallest theta upward.
      If setting a species to zero reduces max|M_surf@r|, accept it. This
      identifies the true active set where the PSSH root has exact zeros
      (common in poisoned mechanisms like CO2 on Cu where 80% of species
      are at zero coverage).
    Phase 2 — DD Newton: on the cleaned theta, run Newton iterations with
      full DD precision for rates, residual, and theta updates.

    Post-processing step — runs once after integration, not JIT-critical.
    """
    M = np.asarray(mkm.M, dtype=np.float64)
    logk = np.asarray(mparams[0], dtype=np.float64)
    p_gas = np.asarray(p_gas, dtype=np.float64)
    theta_init = np.asarray(theta_init, dtype=np.float64)

    nobs = mkm.nobs
    n_sp, n_rxn = M.shape
    n_surf = n_sp - nobs
    M_surf = M[nobs:]
    ro = -M * (M < 0)  # reactant orders (n_sp, n_rxn)

    def _eval(th_hi, th_lo):
        return _dd_rates_and_residual(M_surf, ro, logk, p_gas, th_hi, th_lo,
                                       nobs, n_sp, n_rxn, n_surf)

    # ── Phase 1: Active-set cleanup ──
    # Sweep species from smallest to largest theta. For each, test if
    # setting it to zero (redistributing to the largest species for site
    # balance) reduces the DD residual.
    th_hi = theta_init.copy()
    th_lo = np.zeros(n_surf)

    g_base, _, _ = _eval(th_hi, th_lo)
    pv_base = float(np.max(np.abs(g_base)))

    # Sort by theta (smallest first)
    dom = np.argmax(th_hi)  # dominant species (site balance recipient)
    order = np.argsort(th_hi)

    for k in order:
        if k == dom:
            continue  # never zero-out the dominant species
        if th_hi[k] == 0.0:
            continue  # already zero
        if th_hi[k] > 1e-6:
            continue  # well above zero — cleanup won't help
        # Try setting species k to zero
        try_hi = th_hi.copy()
        try_lo = th_lo.copy()
        saved = try_hi[k]
        try_hi[dom] += saved  # redistribute to dominant
        try_hi[k] = 0.0
        try_lo[k] = 0.0

        g_try, _, _ = _eval(try_hi, try_lo)
        pv_try = float(np.max(np.abs(g_try)))

        if pv_try <= pv_base:
            th_hi = try_hi
            th_lo = try_lo
            pv_base = pv_try

    # ── Phase 2: DD Newton ──
    # Frozen mask: species zeroed during cleanup stay at zero
    frozen = (th_hi == 0.0)
    best_hi, best_lo, best_pv = th_hi.copy(), th_lo.copy(), pv_base
    residuals = [pv_base]

    for it in range(n_iter):
        g, r_hi, r_lo = _eval(th_hi, th_lo)
        pv = float(np.max(np.abs(g)))
        if it > 0:
            residuals.append(pv)
        if pv < best_pv:
            best_hi, best_lo, best_pv = th_hi.copy(), th_lo.copy(), pv

        # Standard Jacobian: J[i,k] = M_surf @ (r * nu_k / theta_k)
        r_f = r_hi + r_lo
        J = np.zeros((n_surf, n_surf))
        for k in range(n_surf):
            thk = max(float(th_hi[k]), 1e-300)
            J[:, k] = M_surf @ (r_f * ro[nobs + k] / thk)

        # Reduced system (site balance: theta[-1] = 1 - sum(theta[:-1]))
        J_red = J[:, :-1] - J[:, -1:]
        J_red = np.nan_to_num(J_red, nan=0.0, posinf=1e30, neginf=-1e30)

        dth_red, _, _, _ = np.linalg.lstsq(J_red, -g, rcond=None)

        # Iterative refinement (2 rounds)
        for _ in range(2):
            r_resid = -g - J_red @ dth_red
            corr, _, _, _ = np.linalg.lstsq(J_red, r_resid, rcond=None)
            dth_red = dth_red + corr

        dth = np.zeros(n_surf)
        dth[:-1] = dth_red
        dth[-1] = -np.sum(dth_red)
        dth[frozen] = 0.0  # frozen species don't move

        # DD line search: try alpha=1 first, backtrack by 0.5
        alpha = 1.0
        accepted = False
        for _ in range(5):
            try_hi = np.zeros(n_surf)
            try_lo = np.zeros(n_surf)
            for k in range(n_surf):
                if frozen[k]:
                    try_hi[k], try_lo[k] = 0.0, 0.0
                    continue
                s = dd_add(jnp.float64(th_hi[k]), jnp.float64(th_lo[k]),
                           jnp.float64(alpha * dth[k]), jnp.float64(0.0))
                try_hi[k], try_lo[k] = float(s[0]), float(s[1])
            if np.all(try_hi[~frozen] > 0):
                g_try, _, _ = _eval(try_hi, try_lo)
                if np.max(np.abs(g_try)) < pv:
                    accepted = True
                    break
            alpha *= 0.5

        if not accepted:
            continue  # skip update, try next iteration from current state

        # Update DD theta (frozen species stay at zero)
        for k in range(n_surf):
            if frozen[k]:
                continue
            s = dd_add(jnp.float64(th_hi[k]), jnp.float64(th_lo[k]),
                       jnp.float64(alpha * dth[k]), jnp.float64(0.0))
            th_hi[k] = max(float(s[0]), 1e-20)
            th_lo[k] = float(s[1]) if th_hi[k] > 1e-20 else 0.0

    # Use best solution
    th_hi, th_lo = best_hi, best_lo
    g_final, _, _ = _eval(th_hi, th_lo)
    pssh_dd = float(np.max(np.abs(g_final)))
    residuals.append(pssh_dd)

    # f64 evaluation at refined theta
    x = np.concatenate([p_gas, th_hi])
    r_f64 = np.array(mkm.r(mparams, [jnp.array(x)]))
    pssh_f64 = float(np.max(np.abs(M_surf @ r_f64)))

    return {
        'theta': th_hi,
        'theta_lo': th_lo,
        'pssh': pssh_dd,
        'pssh_f64': pssh_f64,
        'converged': pssh_dd < 1e-10,
        'residuals': residuals,
    }
