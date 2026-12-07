"""Extended precision (xp) PSSH solver via math.fsum compensated summation.

Uses Python math.fsum for exact-rounding residual computation and iterative
refinement of lstsq solutions.  Not JIT-compiled (pure Python loop) but
converges to ~1e-15 residuals where float64 Newton (pssh_xl_fast) plateaus
at ~1e-8.

Typical use:  first run pssh_xl_fast for speed, then refine unconverged
points with pssh_xp_solve.
"""

import numpy as np
import math as _math


def pssh_xp_solve(M, k_vals, p_gas, nobs, theta_init=None,
                  n_iter=50, tol=1e-10, damping=0.5):
    """Solve PSSH with extended precision using math.fsum.

    Low-level API: takes the stoichiometry matrix and rate constants directly.
    No mkm object needed.

    Args:
        M: (n_species, 2*n_rxn) stoichiometry matrix (interleaved fwd/rev).
        k_vals: (2*n_rxn,) rate constants (NOT log).
        p_gas: (nobs,) gas partial pressures.
        nobs: number of gas (observable) species.
        theta_init: (n_surf,) initial surface coverages.  Uniform if None.
        n_iter: max Newton iterations.
        tol: convergence tolerance on the SCALE-FREE PSSH residual
            max|M_surf @ r| / max|r| -- dimensionless, so it means the same
            thing whatever the rate constants are scaled by.  It was an
            ABSOLUTE max|M_surf @ r| < tol until 2026-08-19: that test scores a
            COLLAPSED state (theta never left its initial guess) as excellent
            whenever every rate is small, which is TRAP-2/TRAP-3 and is the
            reason `pssh.py` states CHORD_SAFEGUARD_RTOL as max|A.r|/max|r|.
        damping: Newton step damping factor (0 < damping <= 1).

    Returns:
        dict with keys:
            'theta':     (n_surf,) converged surface coverages
            'rates':     (n_species,) net production rates (M @ r)
            'residual':  float, max|PSSH residual| (ABSOLUTE, reported)
            'residual_rel': float, max|PSSH residual| / max|r| -- the
                scale-free quantity the `converged` flag and the loop exit
                are both tested against
            'converged': bool -- residual_rel < tol
            'n_iters':   int, iterations actually performed
    """
    M = np.asarray(M, dtype=np.float64)
    k_vals = np.asarray(k_vals, dtype=np.float64)
    p_gas = np.asarray(p_gas, dtype=np.float64)

    n_species, n_col = M.shape
    n_surf = n_species - nobs
    M_surf = M[nobs:]

    # Build sparse reactant lists: for each column j, which species
    # appear as reactants and with what multiplicity.
    reactant_lists = []
    for j in range(n_col):
        reactants = []
        for i in range(n_species):
            order = int(round(-M[i, j]))
            if order > 0:
                reactants.extend([i] * order)
        reactant_lists.append(reactants)

    # Jacobian structure: (column, surface_deriv_idx, other_species)
    # Product rule for arbitrary order: dr/dx_s = k * prod(x[others])
    jac_entries = []
    for j in range(n_col):
        rl = reactant_lists[j]
        for pos in range(len(rl)):
            sp = rl[pos]
            if sp < nobs:
                continue
            others = [rl[k] for k in range(len(rl)) if k != pos]
            jac_entries.append((j, sp - nobs, others))

    # Initial guess
    if theta_init is not None:
        theta = np.array(theta_init, dtype=np.float64).copy()
    else:
        theta = np.ones(n_surf, dtype=np.float64) / n_surf

    def _fsum_residual(th):
        x = np.concatenate([p_gas, th])
        g = np.zeros(n_surf, dtype=np.float64)
        for s in range(n_surf):
            terms = []
            for j in range(n_col):
                m_sj = M_surf[s, j]
                if m_sj == 0:
                    continue
                prod = k_vals[j] * m_sj
                for sp_i in reactant_lists[j]:
                    prod *= x[sp_i]
                terms.append(prod)
            g[s] = _math.fsum(terms)
        return g

    def _fsum_rates(th):
        x = np.concatenate([p_gas, th])
        rates = np.zeros(n_species, dtype=np.float64)
        for sp in range(n_species):
            terms = []
            for j in range(n_col):
                m_j = M[sp, j]
                if m_j == 0:
                    continue
                prod = k_vals[j] * m_j
                for sp_i in reactant_lists[j]:
                    prod *= x[sp_i]
                terms.append(prod)
            rates[sp] = _math.fsum(terms)
        return rates

    def _rate_vector(th):
        """Raw elementary rates r_j = k_j * prod_i x_i^order.

        The denominator of the scale-free residual.  Computed on the SAME
        reactant lists as the residual itself, so `max|M_surf @ r| / max|r|`
        is a pure cancellation measure and carries no units.
        """
        x = np.concatenate([p_gas, th])
        r = np.empty(n_col, dtype=np.float64)
        for j in range(n_col):
            prod = k_vals[j]
            for sp_i in reactant_lists[j]:
                prod *= x[sp_i]
            r[j] = prod
        return r

    def _rel(g, th):
        return float(np.max(np.abs(g[:-1]))
                     / max(float(np.max(np.abs(_rate_vector(th)))), 1e-300))

    converged = False
    n_actual = 0
    for it in range(n_iter):
        n_actual = it + 1
        g = _fsum_residual(theta)
        resid = np.max(np.abs(g[:-1]))  # independent species only
        # SCALE-FREE exit.  `resid` alone is max|M_surf @ r|, which shrinks with
        # the rate constants: scaling every k by 1e-20 divides it by 1e-20 while
        # leaving the coverages exactly as wrong as they were.
        if _rel(g, theta) < tol:
            converged = True
            break

        # Analytical Jacobian (float64)
        x = np.concatenate([p_gas, theta])
        J = np.zeros((n_surf, n_surf), dtype=np.float64)
        for j_col, deriv_idx, others in jac_entries:
            op = k_vals[j_col]
            for oi in others:
                op *= x[oi]
            J[:, deriv_idx] += M_surf[:, j_col] * op

        Jr = J[:-1, :-1] - J[:-1, -1:]
        # Row-scale for balanced conditioning
        row_scale = np.array([max(np.max(np.abs(Jr[s])), 1e-30)
                              for s in range(Jr.shape[0])])
        Jr_s = Jr / row_scale[:, None]
        g_s = g[:-1] / row_scale
        try:
            dt = np.linalg.lstsq(Jr_s, -g_s, rcond=1e-20)[0]
            # Iterative refinement with math.fsum (3 rounds)
            for _ref in range(3):
                r_ref = np.array([
                    _math.fsum([-g_s[s]] + [-Jr_s[s, j] * dt[j]
                               for j in range(len(dt))])
                    for s in range(len(g_s))])
                if np.max(np.abs(r_ref)) < 1e-30:
                    break
                dt_corr = np.linalg.lstsq(Jr_s, r_ref, rcond=1e-20)[0]
                dt = dt + dt_corr
        except Exception:
            break

        dmax = np.max(np.abs(dt))
        alpha = min(damping / (dmax + 1e-30), 1.0)
        theta[:-1] += alpha * dt
        theta = np.maximum(theta, 1e-20)
        s = np.sum(theta[:-1])
        if s >= 1:
            theta[:-1] *= (1 - 1e-15) / s
        theta[-1] = max(1.0 - np.sum(theta[:-1]), 1e-20)

    # Final evaluation — residual over independent surface species only
    # (vacancy rate is linearly dependent via site balance)
    g = _fsum_residual(theta)
    resid = float(np.max(np.abs(g[:-1])))  # exclude vacancy
    resid_rel = _rel(g, theta)
    rates = _fsum_rates(theta)

    return {
        'theta': theta,
        'rates': rates,
        'residual': resid,
        'residual_rel': resid_rel,
        'converged': bool(converged or resid_rel < tol),
        'n_iters': n_actual,
    }
