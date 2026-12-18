"""CSTR steady-state solver + SSITKA isotope response.

The legacy gas balance uses (C_in - C_g) / tau + gamma M_g @ r = 0, with
gamma = rhoa W_cat / (NA V). The physical isobaric modes use inlet residence
time V / Q_in and outlet transport (Q_out / Q_in) C_g. The production factor
is gamma in mol/m³ units and gamma R T / 100000 in bar. The surface equations
require stationary species and each pool's own site inventory.

SSITKA linear dynamics:
  At the PSSH steady state, the isotope exchange follows linear kinetics
  governed by the Jacobian of the rate equations at the fixed point:
    df_iso/dt = R @ f_iso
  where R is the rate matrix at steady state.

Author: Gabriel S. Gusmao (Georgia Tech)
"""

import jax
import jax.numpy as jnp
from jax.lax import Precision
import numpy as np

from circx.mkm.pssh_fast import pssh_xl_fast, _analytical_dr_dx


def _rel_gas_residual(dC, tau, cat_factor, gas_prod):
    """Scale-free CSTR gas-balance residual.

    The balance ``(C_in - C_g)/tau + cat_factor * (M_g @ r) = 0`` is a
    CANCELLATION between two additive terms, so the only meaningful measure of
    "how well is it satisfied" is the leftover divided by the size of the terms
    that had to cancel:

        max|t1 + t2| / max(max|t1|, max|t2|),   t1 = dC/tau,  t2 = cat_factor*gas_prod

    An ABSOLUTE ``max|t1 + t2| < tol`` carries units of concentration/time and
    therefore scores any small-magnitude state -- a depleted feed, a nearly dead
    catalyst, a unit choice -- as excellent.  This is the project's TRAP-2 /
    TRAP-3 pair, and it is the same convention ``circx/mkm/pssh.py`` already
    documents for ``CHORD_SAFEGUARD_RTOL`` (``max|A.r| / max|r|``).

    Both terms exactly zero (no flow imbalance and no net production) is the
    exact solution, and the guarded denominator returns 0.0 there, not NaN.
    """
    t1 = dC / tau
    t2 = cat_factor * gas_prod
    scale = jnp.maximum(jnp.max(jnp.abs(t1)), jnp.max(jnp.abs(t2)))
    return jnp.max(jnp.abs(t1 + t2)) / jnp.maximum(scale, 1e-300)


def _polish_cstr_balances(mkm, mparams, inlet, outlet, theta, tau, factor, T,
                          P_bar, max_steps):
    """Newton correction of native species balances with one inventory per site pool."""
    n = mkm.nobs
    M = np.asarray(mkm.M)
    pool = np.asarray(mkm.pool_indicator)
    capacity = np.asarray(mkm.site_capacity)
    pivots = n + np.array([int(pivot) for pivot, _ in mkm.isites])
    state = np.concatenate((outlet, theta))
    history = []
    for _ in range(max_steps):
        gas = state[:n]
        total = gas.sum()
        fraction = gas / total
        activity = jnp.asarray(np.r_[fraction * P_bar, state[n:]])
        dr_dx, rates = _analytical_dr_dx(mkm, mparams, activity, T)
        source = M @ np.asarray(rates)
        transport = (inlet - gas) / tau
        production = factor * source[:n]
        balance = np.r_[transport + production, source[n:]]
        scale = max(np.max(abs(transport)), np.max(abs(production)), 1e-300)
        history.append(np.max(abs(balance[:n])) / scale)
        jac = M @ np.asarray(dr_dx).T
        jac[:, :n] = (P_bar / total) * (jac[:, :n] - (jac[:, :n] @ fraction)[:, None])
        jac[:n] *= factor
        jac[np.arange(n), np.arange(n)] -= 1 / tau
        balance[pivots] = pool @ state[n:] - capacity
        jac[pivots, :n] = 0
        jac[pivots, n:] = pool
        row_scale = np.maximum(np.max(abs(jac), axis=1), 1e-300)
        step = np.array(jnp.linalg.solve(jac / row_scale[:, None], -balance / row_scale))
        if not np.all(np.isfinite(step)):
            break
        # Limit the step at the boundary while allowing exact zero species to
        # enter the interior. Outward directions at an active bound cannot move.
        step[(state == 0) & (step < 0)] = 0
        decreasing = step < 0
        fraction_to_boundary = np.min(-state[decreasing] / step[decreasing], initial=np.inf)
        state += min(1., .9 * fraction_to_boundary) * step
        if np.all(abs(step) <= 1e-12 * np.maximum(state, 1e-30)):
            break
    return jnp.asarray(state[:n]), jnp.asarray(state[n:]), history


def _cold_cstr_states(mkm, mparams, inlet, tau, factor, T, P_bar):
    """Continue the finite-rate balances from inlet gas and vacant site pools.

    The gas variable is outlet molar flow per inlet volumetric flow, in the
    selected units. This pseudo-time system has the requested stationary
    balances. Its elapsed time is used only to generate initial states.
    """
    n = mkm.nobs
    M = np.asarray(mkm.M)
    capacity = np.asarray(mkm.site_capacity)
    bare = np.zeros(M.shape[0] - n)
    for amount, (pivot, _) in zip(capacity, mkm.isites):
        bare[int(pivot)] = amount
    state = np.r_[inlet, bare]
    paired = M.shape[1] % 2 == 0 and np.array_equal(M[:, ::2], -M[:, 1::2])

    M = jnp.asarray(M)
    feed = jnp.asarray(inlet)

    def activity(x):
        gas = x[:n]
        return jnp.concatenate((P_bar * gas / gas.sum(), x[n:]))

    def derivative(x):
        rates = mkm.r(mparams, [activity(x), T])
        # Subtract each reversible pair before summing across reactions.
        source = M[:, ::2] @ (rates[::2] - rates[1::2]) if paired else M @ rates
        return jnp.concatenate(((feed - x[:n]) / tau + factor * source[:n], source[n:]))

    def jacobian(x):
        gas = x[:n]
        jac = M @ _analytical_dr_dx(mkm, mparams, activity(x), T)[0].T
        columns = jac[:, :n]
        pressure = P_bar / gas.sum() * (columns - (columns @ (gas / gas.sum()))[:, None])
        jac = jac.at[:, :n].set(pressure).at[:n].multiply(factor)
        return jac.at[jnp.arange(n), jnp.arange(n)].add(-1 / tau)

    state_scale = np.r_[np.full(n, inlet.sum()), np.asarray(mkm.pool_indicator).T @ capacity]
    atol = state_scale * np.r_[np.full(n, 1e-14), np.full(len(bare), 1e-23)]
    pool = jnp.asarray(mkm.pool_indicator)
    pivots = n + jnp.array([int(p) for p, _ in mkm.isites])
    inventory = jnp.pad(pool, ((0, 0), (n, 0)))

    # Pseudo-transient continuation. Only the corrected stationary balances
    # are reported. Use a linearly implicit step and replace each redundant
    # balance by its pool constraint to avoid losing the conservation mode.
    @jax.jit
    def advance(x, h, horizon):
        def step(carry):
            i, t, x, h = carry
            h = jnp.minimum(h, horizon - t)
            A = jnp.eye(len(x)) / h - jacobian(x)
            A = A.at[pivots].set(inventory)
            b = derivative(x).at[pivots].set(capacity - inventory @ x)
            scale = jnp.maximum(jnp.max(abs(A), axis=1), 1.e-300)
            delta = jnp.linalg.solve(A / scale[:, None], b / scale)
            y = x + delta
            # Bound progress per species, including entry from zero. This
            # limits seed motion and never certifies a physical solution.
            change = jnp.max(abs(delta) / (abs(x) + 1e-12 * state_scale))
            good = jnp.isfinite(y).all() & jnp.all(y >= -10 * atol) & (change <= 0.1)
            factor = jnp.where(good, jnp.where(change < .05, 1.5, 1.), .25)
            next_x = jnp.where(good, jnp.maximum(y, 0.), x)
            return i + 1, jnp.where(good, t + h, t), next_x, h * factor

        def running(carry):
            i, t, _, h = carry
            return (i < 6000) & (t < horizon) & (t + h > t)

        return jax.lax.while_loop(running, step, (0, 0., x, h))

    h = 1e-8 * tau
    for span in (0.1, 100., 1e5, 1e9):
        _, time, state, h = advance(jnp.asarray(state), h, span * tau)
        if not time >= span * tau:
            return
        yield np.asarray(state)


def cstr_steady_state(mkm, mparams, C_in, tau, W_cat, T, P,
                      rhoa=1.5e20, NA=6.022e23,
                      n_iter_pssh=50, n_iter_gas=30,
                      lr=0.5, tol=1e-10, tol_pssh=1e-8,
                      deflate=True, V=None, *, gas_basis="legacy"):
    """Solve CSTR steady state: gas balance + PSSH surface.

    The isobaric gas balance in concentration units is
        (C_in - (Q_out/Q_in) * C_g) / tau + (rhoa * W_cat) / (NA * V) * M_g @ r = 0.
    The bar form multiplies the source by RT/100000. The legacy form retains
    its original numerical source and unit outlet flow ratio.

    Args:
        mkm: pssh model instance (from circx.mkm.pssh)
        mparams: [logk] model parameters
        C_in: (nobs,) inlet partial pressures [bar] or concentrations
        tau: residence time [s] = V/Q
        W_cat: catalyst weight [g]
        T: temperature [K]
        P: total pressure [Pa]
        rhoa: site density [sites/g_cat], default 1.5e20
        NA: Avogadro's number
        n_iter_pssh: PSSH Newton iterations (50 for CO2)
        n_iter_gas: outer iterations for gas balance
        lr: damping factor for gas update steps
        tol: convergence tolerance on the SCALE-FREE gas residual
            max|t1 + t2| / max(max|t1|, max|t2|) with t1 = (C_in-C_g)/tau and
            t2 = cat_factor*(M_g@r) -- dimensionless, so it means the same
            thing whatever units C_in is expressed in.  It was an ABSOLUTE
            max|t1 + t2| < tol until 2026-08-19; see `_rel_gas_residual`.
        tol_pssh: convergence tolerance on the scale-free surface residual
            max|A@r| / max|r|.  The `converged` flag now requires BOTH -- the
            old flag reported success while saying nothing at all about the
            surface solve, so an unsolved PSSH manifold read as converged.
        deflate: use deflation in PSSH solver
        V: reactor volume [m^3]. If None, defaults to 1 mL.
        gas_basis: in "partial_pressure_bar" and "concentration_mol_m3" modes,
            an isothermal ideal gas enters at total pressure P and residence time
            tau = V/Q_in. The outlet flow adjusts to keep the pressure fixed.
            C_in and returned C_g both use the selected physical basis. The gas
            balance uses Q_out/Q_in * C_g as the outlet transport term. These
            modes refine the gas and surface balances together after the split
            iteration. A failed solve or a boundary surface state triggers a
            bounded finite-rate continuation from feed and vacant sites. Its
            corrected state must satisfy both residual gates and agree with the
            continuation endpoint. "legacy" preserves the original numerical balance and
            output convention, with no ideal-gas conversion.

    Returns:
        dict with:
            'C_g': (nobs,) steady-state gas concentrations
            'theta': (n_surf,) steady-state surface coverages
            'rates': (n_rxn,) reaction rates at steady state
            'gas_rates': (nobs,) net gas production rates (M_g @ r)
            'residual_gas': max|gas balance residual| (ABSOLUTE, reported)
            'residual_gas_rel': the scale-free gas residual the flag uses
            'residual_pssh': max|A @ r| at steady state (ABSOLUTE, reported)
            'residual_pssh_rel': max|A @ r| / max|r|. In physical gas
                modes this also includes the largest surface species defect
                relative to its own gross flux and the site-inventory error.
            'converged': bool -- residual_gas_rel < tol AND
                residual_pssh_rel < tol_pssh (both scale-free)
            'residual_history': (n_iter_gas,) residual at each iteration
    """
    nobs = mkm.nobs
    n_surf = mkm.M.shape[0] - nobs
    P_bar = P / 1e5

    if V is None:
        V = 1e-6  # default 1 mL

    physical_gas = gas_basis != "legacy"
    if physical_gas and (not np.all(np.isfinite([T, P, tau, V, NA, rhoa, W_cat]))
                         or min(T, P, tau, V, NA) <= 0 or min(rhoa, W_cat) < 0):
        raise ValueError("Physical CSTR requires positive T, P, tau, V and NA, and nonnegative catalyst loading")
    cat_factor = rhoa * W_cat / (NA * V)

    C_in = jnp.array(C_in, dtype=jnp.float64)
    if physical_gas:
        rt_bar = 8.31446261815324 * T / 1e5  # bar m³/mol
        if gas_basis == "partial_pressure_bar":
            total_in = P_bar
            cat_factor *= rt_bar
        elif gas_basis == "concentration_mol_m3":
            total_in = P_bar / rt_bar
        else:
            raise ValueError("gas_basis must be legacy, partial_pressure_bar or concentration_mol_m3")
        if (C_in.shape != (nobs,) or np.any(np.asarray(C_in) < 0)
                or not np.isclose(float(jnp.sum(C_in)), total_in, rtol=1e-8, atol=0)):
            raise ValueError("Physical inlet must be nonnegative and sum to P or P/(RT) in its selected units")
    C_g = jnp.array(C_in, dtype=jnp.float64)
    theta = jnp.ones(n_surf, dtype=jnp.float64) / n_surf
    if physical_gas:
        pool = mkm.pool_indicator
        capacity = np.asarray(mkm.site_capacity)
        if not np.all(np.isfinite(capacity) & (capacity > 0)):
            raise ValueError("Physical CSTR requires finite positive site capacities")
        theta = pool.T @ (mkm.site_capacity / jnp.sum(pool, axis=1))

    # JAX-native fixed-point loop via jax.lax.while_loop. This compiles to a
    # single loop primitive that (a) does NOT unroll the iterations (a Python
    # `for` over n_iter_gas=4000 built a 4000-deep XLA graph -> huge compile +
    # OOM/worker crashes), (b) does NOT sync to host each step (the old
    # `float(res_max)` forced a device round-trip every iteration), and (c)
    # EARLY-STOPS once the gas residual drops below tol -- exactly like the old
    # Python `break`, so it does not waste iterations after convergence. The
    # per-iteration residual is written into a preallocated buffer for the
    # returned residual_history (trailing entries stay 0 after early stop).
    T_jnp = jnp.float64(T)
    M_gas = mkm.M[:nobs, :]
    tol_j = jnp.float64(tol)

    def _surface_at(x_pp, coverage):
        x = jnp.concatenate((x_pp, coverage))
        if physical_gas:
            # PSSH takes and returns species in the caller's original order.
            out = pssh_xl_fast(mkm, mparams, [x[mkm.pgli], T_jnp],
                               n_iter=n_iter_pssh, deflate=deflate,
                               check_convergence=True, linsolve="solve")
            return out['x'][mkm.pgl][nobs:]
        out = pssh_xl_fast(mkm, mparams, [x, T_jnp], n_iter=n_iter_pssh,
                           deflate=deflate, check_convergence=True)
        return out['x'][nobs:]

    def _cond(state):
        i, _C_g, _theta, res_max, _hist = state
        return (i < n_iter_gas) & (res_max > tol_j)

    def _body(state):
        i, C_g, theta, _res_max, hist = state
        # 1. PSSH at the current gas composition
        x_pp = C_g / jnp.sum(C_g) * P_bar
        theta = _surface_at(x_pp, theta)
        # 2. rates -> gas production at the current state
        r = mkm.r(mparams, [jnp.concatenate((x_pp, theta)), T_jnp])
        gas_prod = jnp.dot(M_gas, r, precision=Precision.HIGHEST)
        # 3. gas-balance residual (C_in - C_g)/tau + cat_factor*gas_prod = 0,
        #    measured SCALE-FREE against the magnitude of its own two additive
        #    terms (see `_rel_gas_residual`).  The absolute max|.| carries units
        #    of concentration/time; the loop must not stop because the units are
        #    small. For example, at
        #    C_in=[1e-12, 0] the absolute residual floors at 5.2e-11 -- under the
        #    default tol=1e-10 -- while the balance is still 96 percent
        #    unsatisfied relative to its own terms.
        res_max = _rel_gas_residual(C_in - C_g, tau, cat_factor, gas_prod)
        hist = hist.at[i].set(res_max)
        # 4-5. damped direct substitution  C_g <- C_g + lr*(C_g_new - C_g)
        C_g_new = jnp.maximum(C_in + tau * cat_factor * gas_prod, 1e-30)
        C_g = C_g + lr * (C_g_new - C_g)
        return (i + 1, C_g, theta, res_max, hist)

    _init = (0, C_g, theta, jnp.float64(jnp.inf), jnp.zeros(n_iter_gas))
    _i, C_g, theta, _res, residual_history = jax.lax.while_loop(_cond, _body, _init)

    # Final PSSH solve at converged gas composition
    x_pp = C_g / jnp.sum(C_g) * P_bar
    theta = _surface_at(x_pp, theta)
    if physical_gas:
        # Until the final normalization C_g is F_out / Q_in, expressed on the
        # chosen gas basis. Rates depend on its mole fractions.
        C_g, theta, polish_history = _polish_cstr_balances(
            mkm, mparams, np.asarray(C_in), C_g, theta, tau, cat_factor,
            T_jnp, P_bar, n_iter_gas)
        residual_history = np.r_[np.asarray(residual_history)[:int(_i)], polish_history]

    def score(C_g, theta, residual_history):
        # Final state
        x_full_final = jnp.concatenate((C_g / jnp.sum(C_g) * P_bar, theta))
        r_final = mkm.r(mparams, [x_full_final, jnp.float64(T)])
        rates_final = jnp.dot(mkm.M, r_final, precision=Precision.HIGHEST)

        # Gas balance residual at solution.  `residual_gas` stays the ABSOLUTE
        # max|.| it has always been (it is a reported number, not a criterion);
        # `residual_gas_rel` is the scale-free one the flag is built on.
        gas_prod_final = rates_final[:nobs]
        final_res = (C_in - C_g) / tau + cat_factor * gas_prod_final
        res_gas = float(jnp.max(jnp.abs(final_res)))
        rel_gas = float(_rel_gas_residual(C_in - C_g, tau, cat_factor, gas_prod_final))

        # PSSH residual: absolute max|A.r| as before, plus the scale-free
        # max|A.r| / max|r| that `pssh.py` (CHORD_SAFEGUARD_RTOL) already uses.
        Ar = mkm.A.dot(r_final, precision=Precision.HIGHEST)
        pssh_res = float(jnp.max(jnp.abs(Ar)))
        rel_pssh = float(jnp.max(jnp.abs(Ar))
                         / jnp.maximum(jnp.max(jnp.abs(r_final)), 1e-300))

        extra = {}
        if physical_gas:
            flow_ratio = jnp.sum(C_g) / jnp.sum(C_in)
            C_g = C_g / flow_ratio
            gross_surface = jnp.abs(mkm.M[nobs:]) @ jnp.abs(r_final)
            rowwise = float(jnp.max(jnp.abs(rates_final[nobs:]) / jnp.maximum(gross_surface, 1e-300)))
            inventory = float(jnp.max(jnp.abs(mkm.pool_indicator @ theta - mkm.site_capacity)
                                      / mkm.site_capacity))
            rel_pssh = max(rel_pssh, rowwise, inventory)
            extra = {"outlet_to_inlet_volume_flow": flow_ratio, "residual_surface_componentwise": rowwise,
                     "residual_site_inventory": inventory}
        return {
            'C_g': C_g,
            'theta': theta,
            'rates': r_final,
            'net_rates': rates_final,
            'gas_rates': gas_prod_final,
            'residual_gas': res_gas,
            'residual_gas_rel': rel_gas,
            'residual_pssh': pssh_res,
            'residual_pssh_rel': rel_pssh,
            'converged': bool((rel_gas < tol) and (rel_pssh < tol_pssh)),
            'residual_history': np.array(residual_history),
            **extra,
        }

    result = score(C_g, theta, residual_history)
    if not physical_gas or n_iter_gas == 0:
        return result
    if result["converged"] and np.all(np.asarray(theta) > 0):
        return result
    result["converged"] = False
    for relaxed in _cold_cstr_states(mkm, mparams, np.asarray(C_in), tau, cat_factor, T_jnp, P_bar):
        gas, coverage, corrections = _polish_cstr_balances(
            mkm, mparams, np.asarray(C_in), relaxed[:nobs], relaxed[nobs:],
            tau, cat_factor, T_jnp, P_bar, n_iter_gas)
        result = score(gas, coverage, np.r_[residual_history, corrections])
        # Demand agreement with a state actually approached from the inlet.
        # This excludes remote roots reached by a long Newton step across basins.
        if result["converged"]:
            close_gas = np.allclose(gas, relaxed[:nobs], rtol=1e-3, atol=1e-12 * float(C_in.sum()))
            close_surface = np.allclose(coverage, relaxed[nobs:], rtol=1e-3,
                                        atol=1e-10 * np.asarray(mkm.pool_indicator.T @ mkm.site_capacity))
            if close_gas and close_surface:
                return result
            result["converged"] = False
    return result


def cstr_transient(mkm, mparams, C_in, tau, W_cat, T, P,
                   rhoa=1.5e20, NA=6.022e23,
                   n_steps=500, n_tau=20, n_pssh_iter=7,
                   V=None):
    """Integrate CSTR transient: gas partial pressures vs time.

    Euler + PSSH split: surface is algebraic (PSSH at each step),
    gas evolves via explicit Euler timestep.

    Returns dict with 't', 'C_g_traj', 'theta_traj'.
    """
    nobs = mkm.nobs
    n_species = mkm.M.shape[0]
    n_surf = n_species - nobs
    P_bar = P / 1e5

    if V is None:
        Q = 1e-6  # default 1 mL/s
        V = Q * tau

    cat_factor = rhoa * W_cat / (NA * V)
    M_gas = mkm.M[:nobs, :]
    T_jnp = jnp.float64(T)
    dt = n_tau * tau / n_steps

    # Warmstart: PSSH at inlet
    theta0 = jnp.ones(n_surf) / n_surf
    x_full = jnp.concatenate((C_in / jnp.sum(C_in) * P_bar, theta0))
    out = pssh_xl_fast(mkm, mparams, [x_full, T_jnp],
                       n_iter=50, deflate=True, check_convergence=True)
    theta = out['x'][nobs:]
    C_g = jnp.array(C_in)

    # Storage
    t_arr = np.zeros(n_steps + 1)
    C_g_arr = np.zeros((n_steps + 1, nobs))
    theta_arr = np.zeros((n_steps + 1, n_surf))
    C_g_arr[0] = np.array(C_g)
    theta_arr[0] = np.array(theta)

    for step in range(n_steps):
        # Rates at current state
        x_pp = C_g / jnp.maximum(jnp.sum(C_g), 1e-30) * P_bar
        x_full = jnp.concatenate((x_pp, theta))
        r = mkm.r(mparams, [x_full, T_jnp])
        gas_prod = jnp.dot(M_gas, r, precision=Precision.HIGHEST)

        # Euler step: dC/dt = (C_in - C_g)/tau + cat_factor * M_g @ r
        dCdt = (C_in - C_g) / tau + cat_factor * gas_prod
        C_g = C_g + dt * dCdt
        C_g = jnp.maximum(C_g, 1e-30)

        # PSSH at new gas composition
        x_pp_new = C_g / jnp.maximum(jnp.sum(C_g), 1e-30) * P_bar
        x_full_new = jnp.concatenate((x_pp_new, theta))
        out = pssh_xl_fast(mkm, mparams, [x_full_new, T_jnp],
                           n_iter=n_pssh_iter, deflate=False,
                           check_convergence=False)
        theta = out['x'][nobs:]

        t_arr[step + 1] = (step + 1) * dt
        C_g_arr[step + 1] = np.array(C_g)
        theta_arr[step + 1] = np.array(theta)

    return {
        't': t_arr,
        'C_g_traj': C_g_arr,
        'theta_traj': theta_arr,
        'C_g_ss': np.array(C_g),
        'theta_ss': np.array(theta),
    }


def cstr_conversion_sweep(mkm, mparams, C_in, T, P, W_cat,
                          tau_values, rhoa=1.5e20, NA=6.022e23,
                          n_iter_pssh=50, n_iter_gas=30, V=None):
    """Sweep over residence times and compute CSTR conversion.

    Args:
        mkm, mparams, C_in, T, P, W_cat, rhoa, NA: as in cstr_steady_state
        tau_values: array of residence times to sweep
        V: reactor volume [m^3]

    Returns:
        dict with arrays indexed by tau:
            'tau': residence times
            'conversion': conversion at each tau
            'C_g': gas concentrations at each tau
            'theta': surface coverages at each tau
    """
    results_list = []
    for tau_val in tau_values:
        sol = cstr_steady_state(
            mkm, mparams, C_in, float(tau_val), W_cat, T, P,
            rhoa=rhoa, NA=NA, n_iter_pssh=n_iter_pssh,
            n_iter_gas=n_iter_gas, V=V,
        )
        conv = 1.0 - float(sol['C_g'][0]) / float(C_in[0])
        results_list.append({
            'tau': float(tau_val),
            'conversion': conv,
            'C_g': sol['C_g'],
            'theta': sol['theta'],
            'residual_gas': float(sol['residual_gas']),
        })

    return {
        'tau': [r['tau'] for r in results_list],
        'conversion': [r['conversion'] for r in results_list],
        'C_g': [r['C_g'] for r in results_list],
        'theta': [r['theta'] for r in results_list],
        'residual_gas': [r['residual_gas'] for r in results_list],
    }


import re as _re


def _parse_atoms(sp):
    """Parse an elemental atom-count dict from a species label.

    Strips the site/phase suffix ('_g', '_s') and the free-site marker '*',
    then counts element occurrences.  The empty site '*_s' -> {} (carries no
    atoms), which is exactly what the isotope tracer needs: a vacancy carries
    no label.
    """
    clean = sp.replace('_g', '').replace('_s', '').replace('*', '')
    atoms = {}
    for m in _re.finditer(r'([A-Z][a-z]?)(\d*)', clean):
        el = m.group(1)
        n = int(m.group(2)) if m.group(2) else 1
        if el:
            atoms[el] = atoms.get(el, 0) + n
    return atoms


def _tracer_atom_counts(sps, labeled_species_idx, tracer_element=None):
    """Per-species tracer-atom count `a` (the vacancy always gets 0).

    Two modes:

    * ``tracer_element`` given  ->  single-isotope trace: ``a_i`` is the number
      of atoms of that element in species i (e.g. the C of 13CO2).  This is the
      strict, per-reaction atom-conserving isotope operator.

    * ``tracer_element is None`` (default)  ->  site-occupancy trace: every real
      adsorbed / gas species carries the label (``a_i = 1``) and ONLY the empty
      site '*' is unlabelled (``a_i = 0``).  This is the natural default for a
      surface SSITKA where the transient tracks the whole labelled surface pool;
      the empty vacancy carries no matter, so the label cannot flow through it.

    In BOTH modes the vacancy '*' -> 0, which is the essential correction: label
    transfer must not couple through the empty site (the pollution present in
    the old M @ (dr/dx)^T operator).
    """
    per_species = [_parse_atoms(s) for s in sps]

    if tracer_element is not None:
        a = np.array([float(atoms.get(tracer_element, 0))
                      for atoms in per_species], dtype=np.float64)
        return a, tracer_element

    # site-occupancy label: 1 for every atom-bearing species, 0 for the vacancy
    a = np.array([1.0 if atoms else 0.0 for atoms in per_species],
                 dtype=np.float64)
    return a, "occupancy"


def ssitka_response(mkm, mparams, theta_ss, C_g_ss, T, P,
                    tau=None, V=None, Q=None,
                    t_eval=None, labeled_species_idx=0, tracer_element=None):
    """Compute SSITKA isotope transient response at CSTR/PSSH steady state.

    Steady-State Isotopic Transient Kinetic Analysis (Shannon & Goodwin,
    Chem. Rev. 95 (1995) 677).  At steady state the total amounts N_i of every
    species are frozen; a step switch of the feed isotope (e.g. 12CO2 -> 13CO2)
    perturbs only the *labeled fraction* f_i of each species.  The label is a
    passive scalar advected by the (constant) steady-state reaction fluxes.

    This is NOT the concentration Jacobian.  Writing L_i = N_i * a_i * f_i for
    the labeled tracer-atom inventory (a_i = tracer atoms per molecule of i),
    the tracer balance for a directional elementary step j with steady-state
    flux r_j >= 0 is pure atom bookkeeping:

        dL_i/dt = sum_j [ prod_ij  a_i r_j  phi_j ]      (label arriving in i)
                - sum_j [ react_ij a_i r_j  f_i   ]      (labeled i consumed)
                - (gas only) f_i / tau                   (CSTR washout)

    where phi_j = (sum_s react_sj a_s f_s) / (sum_s react_sj a_s) is the labeled
    fraction of the tracer atom entering step j.  Crucially, the empty site '*'
    has a_* = 0, so it drops out of phi_j: label transfer through the vacancy is
    NOT polluted by the multi-reactant concentration coupling that contaminates
    the naive M @ (dr/dx)^T operator.

    Dividing by S_i = N_i * a_i gives the linear tracer operator R (1/s):

        df/dt = R @ f,   R = diag(1/S) @ (T_transfer - diag(consumption))
                                       - diag(washout)

    Its slowest surface eigenvalue is the reciprocal surface residence time,
    tau_surf = N/F (coverage / turnover flux).  For the minimal mechanism
    A_g+* -> A*, A* -> B_g+* this is exactly -k2 (tau = 1/k2), independent of
    the coverages -- the certified target of the V&V gate.

    Args:
        mkm: pssh model instance
        mparams: [logk]
        theta_ss: (n_surf,) steady-state surface coverages
        C_g_ss: (nobs,) steady-state gas concentrations
        T: temperature [K]
        P: total pressure [Pa]
        tau: CSTR residence time [s] = V/Q.  If None and V,Q given, tau=V/Q.
             If all None, no washout term (closed / isolated tracer balance).
        V, Q: reactor volume [m^3] and volumetric flow [m^3/s] (used if tau None)
        t_eval: (n_t,) time points [s].  If None, spans ~5x slowest tracer mode.
        labeled_species_idx: index of the fed labeled gas species (default 0)
        tracer_element: element symbol of the label; inferred if None.

    Returns:
        dict with:
            'eigenvalues': (n,) eigenvalues of tracer operator R (1/s), sorted
            'eigenvectors': (n, n) eigenvectors
            'time_constants': (n,) = 1/|Re(eigenvalue)| for each mode
            'response': (n_t, n_species) tracer decay f(t) (label washout)
            't': (n_t,) time points
            'R': (n_species, n_species) tracer operator
            'f0': (n_species,) initial labeled fractions (1 for tracer species)
            'tracer_element': the element that was traced
            'tau': the washout residence time used (or None)
    """
    nobs = mkm.nobs
    n_species = mkm.M.shape[0]
    P_bar = P / 1e5

    if tau is None and (V is not None and Q is not None):
        tau = float(V) / float(Q)

    # Steady-state directional fluxes r_j = k_j * prod(x^order) >= 0.
    # NOTE: do NOT shift logk here -- shifting rescales every flux by a common
    # factor and would corrupt the recovered residence time.
    x_full = jnp.concatenate((C_g_ss / jnp.sum(C_g_ss) * P_bar, theta_ss))
    r_ss = mkm.r(mparams, [x_full, jnp.float64(T)])          # (n_cols,)

    # Total amounts N_i: coverages on the surface, partial pressures in the gas.
    N = jnp.concatenate((C_g_ss / jnp.sum(C_g_ss) * P_bar, theta_ss))

    # Tracer atom counts (vacancy '*' -> 0).
    a, tracer_element = _tracer_atom_counts(
        list(mkm.sps), labeled_species_idx, tracer_element)
    a = jnp.asarray(a, dtype=jnp.float64)

    M = mkm.M
    react = jnp.maximum(-M, 0.0)      # (n_species, n_cols) reactant multiplicity
    prod = jnp.maximum(M, 0.0)        # (n_species, n_cols) product multiplicity

    # Incoming tracer-atom weight per unit flux, and the labeled-fraction map
    # phi_j = (rw^T f)_j / denom_j.
    rw = react * a[:, None]                                   # (n_species, n_cols)
    denom = jnp.sum(rw, axis=0)                               # (n_cols,)
    denom_safe = jnp.where(denom > 0, denom, 1.0)
    phi_map = (rw / denom_safe[None, :]).T                    # (n_cols, n_species)

    # Production (label transfer) operator on f:  Pmat @ phi_map
    Pmat = prod * (r_ss[None, :] * a[:, None])               # (n_species, n_cols)
    T_transfer = jnp.dot(Pmat, phi_map, precision=Precision.HIGHEST)

    # Consumption coefficient of labeled i:  a_i * sum_j react_ij r_j.
    consumption = a * jnp.sum(react * r_ss[None, :], axis=1)  # (n_species,)

    # S_i = N_i * a_i (total tracer-atom inventory of species i). Non-tracer
    # species (a_i = 0) get an all-zero row -> eigenvalue 0, harmless.
    S = N * a
    inv_S = jnp.where(S > 0, 1.0 / jnp.where(S > 0, S, 1.0), 0.0)

    L_op = T_transfer - jnp.diag(consumption)                # d L / d f
    R_mat = inv_S[:, None] * L_op                            # d f / d f

    # CSTR washout: -1/tau on the gas diagonal only (surface has no washout).
    if tau is not None:
        gas_mask = (jnp.arange(n_species) < nobs).astype(jnp.float64)
        # only apply to gas species that actually carry the tracer
        washout = gas_mask * (a > 0).astype(jnp.float64) / float(tau)
        R_mat = R_mat - jnp.diag(washout)

    # Eigendecomposition (for reported time constants).
    eigvals, eigvecs = jnp.linalg.eig(R_mat)
    time_constants = 1.0 / (jnp.abs(eigvals.real) + 1e-30)
    sort_idx = jnp.argsort(-time_constants)
    eigvals_sorted = eigvals[sort_idx]
    eigvecs_sorted = eigvecs[:, sort_idx]
    tc_sorted = time_constants[sort_idx]

    # Time grid: span a few multiples of the slowest *finite* tracer mode.
    if t_eval is None:
        finite_tc = np.array(tc_sorted.real)
        finite_tc = finite_tc[np.isfinite(finite_tc) & (finite_tc < 1e12)]
        t_max = float(finite_tc.max()) * 5 if finite_tc.size else 10.0
        t_max = max(t_max, 10.0)
        t_eval = jnp.linspace(0, t_max, 1000)
    t_eval = jnp.array(t_eval, dtype=jnp.float64)

    # Decay experiment: at t=0 every tracer-carrying species is fully labeled
    # (f=1); the feed switches to unlabeled and the label washes out.
    f0 = jnp.where(a > 0, 1.0, 0.0)

    # Response via eigendecomposition:  f(t) = V diag(exp(lam t)) V^{-1} f0.
    # The tracer operator is dissipative (Re(lam) <= 0); we clamp the real part
    # at 0 so that float round-off on the >20-order-of-magnitude spectrum (k
    # spans 1e30 for CO2) can never manufacture an exponentially growing mode.
    V_inv = jnp.linalg.pinv(eigvecs)
    c0 = V_inv @ f0.astype(eigvecs.dtype)
    lam_stable = jnp.minimum(eigvals.real, 0.0) + 1j * eigvals.imag

    def _response_at_t(t):
        return jnp.real(eigvecs @ (jnp.exp(lam_stable * t) * c0))

    response = jax.vmap(_response_at_t)(t_eval)

    return {
        'eigenvalues': eigvals_sorted,
        'eigenvectors': eigvecs_sorted,
        'time_constants': tc_sorted.real,
        'response': response,
        't': t_eval,
        'R': R_mat,
        'f0': f0,
        'tracer_element': tracer_element,
        'tau': tau,
    }
