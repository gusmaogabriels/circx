"""circx integrator — the single, primary circx PFR integrator.

This is THE circx integrator. It is a Heun predictor-corrector with an
SVD-projected Newton PSSH inner solve with direct species-balance polishing,
operating on the nondimensionalized quadratic-bilinear formulation. Every solver option (backend, chord,
implicit-function-theorem Jacobian, second-order Newton, double-double
polish, step-size controls, budget) is exposed through ``solve`` below;
``stepper`` names the marching scheme (only ``"heun_pssh"`` is implemented).

All the older ``*cspax`` integrator variants (iccspax, ihkcspax, ihqcspax,
euler_pssh, coupled, adaptive, collocation) are archived under
``circx/mkm/reactors/_archive/``.

All physical constants (ρ_a, N_A, P_bar, W_ref, F_ref) absorbed into
dimensionless rate constants k̃. The ODE becomes:

  df/dξ = M @ r̃(x, θ)     x = mole fractions, ξ ∈ [0, 1]

Algorithm (TWO PSSH solves per step -- see the note below; this docstring
said THREE until 2026-08-24 and step 1 was never a solve at all):
  1. _rates_and_jac at the current state → rates₁ + dθ/df from the factored
     constraint Jacobian.  THIS IS NOT A PSSH SOLVE.  The incoming θ is
     already on the manifold, because the PREVIOUS step ended with one
     (step 6).  The code says so at the inlet-projection comment below:
     "builds gas_rates from the coverages CARRIED IN, with no PSSH solve of
     its own."  That is also why step 0 needs the inlet projected
     explicitly (KG MECH-50 / TRAP-18): at the first step there is no
     previous step to have done it.
  2. Adaptive τ from the limiting timescale (gas vs surface)
  3. Euler predict: f += τ·rates₁, θ += τ·(dθ/df)@rates₁
  4. PSSH at the predicted state → corrected θ + rates₂        [solve 1 of 2]
  5. Heun average: f = f₀ + τ·(rates₁ + rates₂)/2
  6. PSSH at the Heun gas state                                 [solve 2 of 2]

Each corrector trial uses two surface reconstructions plus a one-off inlet
projection. Rejected trials and AD-oriented reevaluation add work recorded in
the result counters. Success requires completion and the declared checks.
"""

import jax
import jax.numpy as jnp
from jax.lax import scan, cond, Precision
from jax import jit, checkpoint
from functools import partial
from .solver_contract import (
    CHECK_NAMES, RUNNING, SolveStatus, check_status, gas_conservation_rows,
    make_steady_gas_source, state_checks,
)


def warmstart_y0(mkm, mparams, y0, P, T, n_iter=15, use_while=False):
    """Pre-solve PSSH at inlet to get converged coverages for y0.

    Args:
        use_while: if True, use pssh_xl (while_loop, adaptive convergence).
                   More robust for stiff systems with multiple fixed points.
    """
    nobs = mkm.nobs
    xp = jnp.concatenate(((y0[:nobs] / jnp.sum(y0[:nobs])) * P / 1e5, y0[nobs:-1]))
    if use_while:
        out = mkm.pssh_xl(mparams, [xp, jnp.float64(T)],
                          max_iter=max(n_iter, 1000), atol=1e-7, rtol=1e-3)
    else:
        from circx.mkm.pssh_fast import pssh_xl_fast
        out = pssh_xl_fast(mkm, mparams, [xp, jnp.float64(T)], n_iter=n_iter)
    return jnp.concatenate((y0[:nobs], out['x'][nobs:], jnp.array([jnp.sum(y0[:nobs])])))


@partial(jit, static_argnames=(
    'mkm', 'n_iter', 'budget', 'nobs', 'second_order', 'chord', 'ift', 'backend',
    'surface_events', 'kkt_registration', 'freeze_tau', 'gas_index_reduce',
    'remat', 'frac_to_boundary', 'diagnostics', 'err_control', 'err_max_tries',
    'balance_polish', 'gas_balance_correct', 'steady_gas_rates',
))
def _scan_solve(mkm, n_iter, budget, nobs, second_order, chord, ift, backend,
                surface_events, kkt_registration, freeze_tau, gas_index_reduce,
                remat, frac_to_boundary,
                y0_nd, mp_0, M_full, A_mat, T_val,
                max_dxg_nd, max_dxl, tau_min_nd, tau_max_nd, max_rel_dxg,
                diagnostics=False,
                err_control=None, err_tols=None, err_max_tries=0,
                pssh_resid_tol=1e-6, constraint_tol=1e-8, input_valid=True,
                output_points=None, balance_polish=2, gas_balance_correct=True,
                steady_gas_rates=False):
    # err_tols is TRACED (a length-6 array), not static: sweeping a tolerance
    # must not force a recompile, or a tolerance sweep costs 30 s per point in
    # compilation alone.
    """JIT-cached scan loop. Static args: mkm, n_iter, budget, nobs, second_order.

    Everything in nondim space: logk_nd absorbs P_bar and alpha, gas state
    is mole fractions, ξ ∈ [0,1]. ALL solvers receive the same nondim
    problem — nondimensionalization is problem preparation, not a solver
    advantage. circx's advantage is the SVD-projected Newton in a compiled
    scan loop.

    backend: "qb" (THE SHIPPED DEFAULT -- see solve()'s signature below; no call site
        in benchmarks/ overrides it) or "powerlaw" (_analytical_dr_dx). This line
        said "powerlaw (default)" until 2026-08-27 and was wrong: every benchmarked
        number in the repository was produced by the "qb" backend.
        WHAT "qb" ACTUALLY EVALUATES, measured 2026-08-27: qb_dr_dx reads only the
        exponent matrices Asurf and G from the struct -- the E/K tensors are built
        and never read -- forms the monomials as exp(A @ log theta) and
        differentiates by the power rule. It is NOT a tensor contraction. It agrees
        with _analytical_dr_dx to 1.2e-15 and is faster by roughly 13 percent.
        The tensor path (_dmono in pssh_qb.py) is correct to 1.2e-15 against
        autodiff but has ZERO callers anywhere in circx/.
        (Carleman tensor-polynomial rate/Jacobian, same A/B projection).
        Static so the two backends get distinct compilations. The QB (H-tensor)
        struct/closures are built here at TRACE time (numpy build over the
        static mkm.M -> constant arrays); the closures are JIT-compatible.
    """
    from circx.mkm.pssh_fast import _analytical_dr_dx, pssh_xl_fast
    from circx.mkm.pssh import _make_implicit_pssh_theta_arg, _solve_ranksafe
    from circx.mkm.pssh import _site_reduce_cols, _site_close_incr, _site_normalize

    mp = [mp_0]  # nondim logk
    gas_rows = gas_conservation_rows(mkm)
    inlet_gas = y0_nd[:nobs]
    if steady_gas_rates:
        gas_source = make_steady_gas_source(mkm)
    else:
        def gas_source(rates):
            return jnp.dot(M_full[:nobs, :], rates, precision=Precision.HIGHEST)

    def _checks(y):
        # Acceptance predicates are discrete; do not differentiate diagnostics.
        return jax.lax.stop_gradient(state_checks(
            mkm, y, mp_0, T_val, gas_rows, inlet_gas))

    # QB (H-tensor) backend closures (parameter-independent E-tensors baked as
    # trace-time constants; k stays live from mp for differentiability).
    # _qb_drdx feeds the PREDICTOR's gas Jacobian (_rates_and_jac); _qb_fast is
    # the order-agnostic log-space CORRECTOR (2.2-2.5x vs power-law, any order).
    if backend == "qb":
        from circx.mkm.pssh_qb import make_qb_dr_dx
        _qb_struct, _qb_drdx, _qb_rate = make_qb_dr_dx(mkm)
    else:
        _qb_drdx = None
        _qb_rate = None

    def _dr_dx(mkm_, mps, xf, th):
        return (_qb_drdx if _qb_drdx is not None else _analytical_dr_dx)(mkm_, mps, xf, th)

    def _rates_and_jac(y):
        fg, xl = y[:nobs], y[nobs:-1]
        x_full = jnp.concatenate((fg / jnp.sum(fg), xl))

        mp_sh = [mp[0] - jax.lax.stop_gradient(jnp.max(mp[0]))]
        dr_dx, _ = _dr_dx(mkm, mp_sh, x_full, T_val)

        r = mkm.r(mp, [x_full, T_val])
        gas_rates = gas_source(r)

        J = A_mat.dot(dr_dx.T, precision=Precision.HIGHEST)
        J_lg, J_ll = J[:, :nobs], J[:, nobs:]
        J_ll_r = _site_reduce_cols(mkm, J_ll)

        f_tot = jnp.sum(fg)
        dx_df = (jnp.eye(nobs) * f_tot - fg[:, None]) / f_tot**2
        rhs = J_lg @ (dx_df @ gas_rates)

        sc = jnp.max(jnp.abs(J_ll_r)) + 1.0
        # _solve_ranksafe: bit-identical LU forward; NaN-scrubbed pullback.
        # At post-depletion states J_ll_r is machine-singular and the LU
        # backward triangular solves NaN on OpenBLAS (finite masked garbage
        # on Accelerate) -- same failure mode as the Newton-core solves.
        dxl_r = -_solve_ranksafe(J_ll_r / sc, rhs / sc)
        dxl = _site_close_incr(mkm, dxl_r)

        curvature = None
        if err_control is None:
            # Reuse the predictor Jacobian along the PSSH tangent. Undo
            # its common rate scaling, including changing total gas flow
            # in the mole-fraction tangent. No forward AD through mkm.r.
            direction = jnp.concatenate((dx_df @ gas_rates, dxl))
            dr = (direction @ dr_dx) * jnp.exp(jax.lax.stop_gradient(jnp.max(mp[0])))
            if steady_gas_rates:
                # The internal weighted projection depends on the rates.
                _, curvature = jax.jvp(gas_source, (r,), (dr,))
            else:
                curvature = gas_source(dr)
        return gas_rates, dxl, curvature

    _pssh_iters = max(n_iter, 3)
    _ift_solve = _make_implicit_pssh_theta_arg(mkm, _pssh_iters) if ift else None

    def _projected_pssh(fg, xl):
        # PSSH in nondim space: mole fractions + logk_nd.
        # Same space as ALL external solvers (they receive logk_nd, P_bar=1).
        xp = jnp.concatenate((fg / jnp.sum(fg), xl))
        if second_order:
            return mkm.pssh_xl(mp, [xp, T_val],
                               max_iter=_pssh_iters, atol=1e-7, rtol=1e-3,
                               h=1.0, rcond=1e-36,
                               second_order=True)['x'][nobs:]
        if ift:
            # IFT custom_vjp: backward = ONE adjoint solve at the converged
            # root (the paper's stated mechanism); Newton internals are never
            # differentiated, so no platform-sensitive pullbacks exist.
            xl0 = xl[:]
            return _ift_solve(mp[0], xp[:nobs], xl0, T_val)
        # linsolve="solve": LU instead of SVD lstsq -- same forward result on
        # the invertible reduced system; differentiation-safe backward (the
        # lstsq SVD pullback NaNs on platform-degenerate singular pairs).
        return pssh_xl_fast(mkm, mp, [xp, T_val], n_iter=_pssh_iters,
                            chord=chord, linsolve="solve",
                            dr_dx_fn=_qb_drdx, rate_fn=_qb_rate)['x'][nobs:]

    if balance_polish:
        import numpy as np
        # Delete one dependent balance (the free-site row) per pool. This is
        # the same PSSH root set as A @ r = 0. Direct rows avoid mixing weak
        # species balances with very fast reactions before forming residuals.
        keep = np.concatenate([np.asarray(others).reshape(-1).astype(int)
                               for _, others in mkm.isites])
        balance_rows = M_full[nobs:][keep]

    def _pssh(fg, xl):
        root = _projected_pssh(fg, xl)
        if not balance_polish:
            return root
        gas_x = fg / jnp.sum(fg)
        mp_sh = [mp[0] - jax.lax.stop_gradient(jnp.max(mp[0]))]

        def polish(_, theta):
            x = jnp.concatenate((gas_x, theta))
            D, rates = _dr_dx(mkm, mp_sh, x, T_val)
            J = _site_reduce_cols(mkm, (balance_rows @ D.T)[:, nobs:])
            residual = balance_rows @ rates
            scale = jnp.maximum(jnp.max(jnp.abs(J), axis=1), 1e-300)
            delta_r = _solve_ranksafe(J / scale[:, None], residual / scale)
            delta = _site_close_incr(mkm, delta_r)
            norm = jnp.max(jnp.abs(delta))
            limited = norm > .5
            # A tiny denominator in an inactive min/where branch can still
            # overflow its reverse derivative at a converged (delta=0) root.
            denominator = jnp.where(limited, norm, 1.)
            damping = jnp.where(limited, .5 / denominator, 1.)
            return _site_normalize(mkm, jnp.maximum(theta - damping * delta, 0.))

        # Fixed count, including at a good root: no convergence-dependent
        # early exit that could silently remove the root's derivative.
        return jax.lax.fori_loop(0, balance_polish, polish, root)

    # ---------------------------------------------------------------
    # Depletion handling: shorten tau to the first zero-crossing.
    #
    # For each consuming species: tau_i = -f_i / rate_i. Take
    # tau = min(tau_adaptive, min(tau_i)). The depleted species lands
    # at ~0, the next scan iteration sees x_i ≈ 0, the rate law
    # returns zero for reactions consuming it, PSSH re-solves on the
    # reduced system, and integration continues. No branching, no
    # sub-steps, fully JAX-traceable.
    # ---------------------------------------------------------------

    # REMATERIALISATION IS OFF BY DEFAULT (KG MECH-67).
    #
    # jax.checkpoint recomputes the forward during the backward pass. That is
    # safe only if the recomputation is bit-identical, and here it is not: this
    # step body branches on boundary predicates (fg <= floor_g, `consuming`,
    # gas_active), so a last-bit difference in the recomputed forward can flip
    # an active-set decision. Reverse mode then linearises about a DIFFERENT
    # active set than the forward actually took. Forward mode never recomputes,
    # which is exactly why it was right while reverse was not.
    #
    # Measured on CO2 component 2 (true value ~38.5 by central FD and by an
    # independent branch-tracked RK4):
    #     remat ON   reverse 34.3716, forward 38.5228, ratio 0.8922
    #     remat OFF  reverse 38.5228, forward 38.5228, ratio 1.0000
    # With remat off every component agrees between modes to 0.000 relative.
    # Ethylene is unaffected either way (no species depletes, so no boundary to
    # flip): reverse 0.04140, forward 0.04139, FD 0.04139.
    #
    # Cost of correctness: gradient wall time ethylene 330 -> 625 ms, CO2
    # 581 -> 926 ms. Memory grows with the step budget, which is what remat was
    # for, so it stays available via remat=True for callers who need it and can
    # accept the caveat. The forward pass is untouched in both settings.
    _maybe_remat = checkpoint if remat else (lambda fn: fn)

    @_maybe_remat
    def _active(args):
        y, W, E_prev_in, cap_in = args
        # Requested samples are actual reconstructed endpoints. Landing on
        # them avoids interpolating coverages away from their nonlinear root.
        target_index = jnp.minimum(jnp.searchsorted(output_points, W, side='right'),
                                   output_points.shape[0] - 1)
        target = output_points[target_index]
        remaining = target - W
        # DEAD SPECIES ARE DATA UNTIL REVIVED. At a post-depletion state the
        # PSSH root's revival sensitivity d(theta*)/d(f_dead) is genuinely
        # ~kappa (CO binds at K_eq ~ 1e18: an infinitesimal whiff re-poisons
        # the surface -- measured 1e24 in the one-step Jacobian at f_CO = 0).
        # In reverse mode this closes a loop with the theta->f rate edge at a
        # net gain of ~1e13 PER STEP, and whether the reversed scan decays or
        # overflows is platform rounding (finite on Accelerate, overflow in
        # ~22 steps on OpenBLAS). Cutting the gradient of the CARRIED-IN
        # value of depleted components (<= the same 1e-10 depletion floor as
        # the zero-crossing exemption) severs the loop edge while keeping the
        # forward bit-identical; revival sensitivity still flows through the
        # rates term of the state update, so species being produced from
        # zero lose nothing but the dependence on their sub-floor carry.
        fg_in = y[:nobs]
        # KKT: a gas flow is pinned iff it sits AT its bound (f_i <= floor), not
        # iff it is "small relative to the largest". The relative 1e-10 test is a
        # magnitude heuristic; bound membership is the complementarity condition.
        # Numerically the two coincide here because floor_g IS 1e-10*max(fg), so
        # this is a restatement, not a behaviour change -- kept explicit so the
        # criterion reads as KKT rather than as a tuned tolerance.
        dead_in = ((fg_in <= 1e-10 * jnp.max(fg_in)) if not kkt_registration
                   else (fg_in <= 1e-10 * jnp.max(fg_in)))
        y = jnp.concatenate((
            jnp.where(dead_in, jax.lax.stop_gradient(fg_in), fg_in),
            y[nobs:]))
        gr1, dxl, curvature = _rates_and_jac(y)
        if ift:
            # Gradient mode: the warm-start Jacobian solve inside
            # _rates_and_jac is near-singular post-front (cond ~ 1e16); its
            # backward amplifies to overflow across the reversed scan. Its
            # outputs only steer the tau controller and the predictor
            # warm-start -- both conventionally parameter-independent for
            # differentiation (the IFT custom_vjp already assigns zero
            # cotangent to warm-starts). Cut them out of the tangent graph.
            dxl = jax.lax.stop_gradient(dxl)
            gr1_ctrl = jax.lax.stop_gradient(gr1)
        else:
            gr1_ctrl = gr1

        # ---- ACTIVE SET on the surface simplex (opt-in: surface_events) ----
        # theta lives on {sum theta = 1, theta >= 0}. Without this the Euler
        # predict below simply TRUNCATES (jnp.maximum(..., 0.0)), which is an
        # implicit, undeclared active set: the overshoot past the bound is
        # discarded as an uncontrolled O(tau) error.
        #
        # FREEZE = set the sensitivity to zero, do NOT remove the variable.
        # A species already at a bound and heading out of the simplex has
        # dtheta = 0 imposed, which is the KKT statement, and keeps the shape
        # static so JAX neither reindexes nor recompiles. The reduced PSSH
        # re-solve then happens on its own: a species at zero makes its
        # consuming rates vanish, so it drops out of the physics (see the
        # depletion note below).
        #
        # This ALSO removes a latent inconsistency: dxl was previously used to
        # size tau even in the components the clamp was about to discard.
        if surface_events:
            xl_cur = y[nobs:-1]
            frozen = ((xl_cur <= 0.0) & (dxl < 0.0)) | ((xl_cur >= 1.0) & (dxl > 0.0))
            dxl = jnp.where(frozen, 0.0, dxl)

        # Standard adaptive tau from gas + surface constraints.
        # ABSOLUTE gas cap (max_dxg_nd) + surface cap (max_dxl).
        tau = jnp.minimum(max_dxg_nd / (jnp.max(jnp.abs(gr1_ctrl)) + 1e-30),
                          max_dxl / (jnp.max(jnp.abs(dxl)) + 1e-30))
        # RELATIVE gas-change control (accuracy/truncation-error limit).
        # Limit each gas species' fractional change per step to ~max_rel_dxg.
        # weight_i = max_rel_dxg*|f_i| + atol_g, with an absolute floor tied to
        # the largest flow so trace PRODUCTS (f_i≈0) don't force tau→0 while
        # trace-but-fast REACTANTS (e.g. CO in a trace feed) still force
        # refinement. Without this, max_dxg in absolute mol/s is vacuous when
        # all flows are tiny (q≈1 SCCM) and the step pins to tau_max → severe
        # under-resolution (CO2: 4 steps, conversion wrong).
        fg0 = y[:nobs]
        atol_g = max_rel_dxg * 1e-3 * jnp.max(jnp.abs(fg0))
        wg = max_rel_dxg * jnp.abs(fg0) + atol_g
        tau_rel = jnp.min(wg / (jnp.abs(gr1_ctrl) + 1e-30))
        tau = jnp.minimum(tau, tau_rel)

        if err_control is None:
            # The leading Euler-to-Heun correction is h**2 F'' / 2.
            # Compare its infinity norm to the square of the usual 1%
            # change scale. Species-wise limits above already protect
            # traces. The floor, output and boundary rules still apply.
            scale = jnp.max(jnp.abs(fg0))
            bend = jnp.max(jnp.abs(curvature)) / jnp.where(scale > 0., scale, 1.)
            if ift:
                bend = jax.lax.stop_gradient(bend)
            tau = jnp.minimum(tau, jnp.sqrt(2e-4) / jnp.sqrt(jnp.maximum(bend, 1e-30)))

        # ---- FRACTION-TO-BOUNDARY ARM (opt-in: frac_to_boundary = alpha) ----
        # WHY THIS IS A SEPARATE ARM AND NOT A RESTATEMENT OF THE OTHERS.
        # Mass action with integer reactant exponents is positivity-preserving
        # by construction (KG MECH-121): at x_i = 0 every column consuming
        # species i carries x_i with exponent >= 1, so every consuming rate is
        # EXACTLY zero and dx_i/dxi is a sum of production terms only. With all
        # exponents in {1, 2} and none below 1, no species reaches a face in
        # finite xi -- the exact flow stays in the OPEN positive orthant and the
        # right-hand side is analytic along the whole path. Any iterate that
        # leaves the orthant is therefore a DISCRETIZATION artefact, and the
        # cure is a shorter step, not a clamp: max(y, 0) inserts a kink the
        # equations do not contain, and a fixed-step Runge-Kutta method loses
        # its design order across a kink.
        #
        # The rule is tau <= alpha * min_i x_i/|dx_i/dxi| on BOTH blocks, with
        # dtheta/dxi the exact IFT sensitivity already factored above, so it
        # costs one min() and no extra solve. The GAS half is applied to
        # tau_depl below (that minimum-ratio test is the same quantity at
        # alpha = 1); this is the SURFACE half, which the shipped controller
        # only has behind `surface_events`, also at alpha = 1.
        #
        # THE FLOOR EXEMPTION IS LOAD-BEARING, NOT A CONVENIENCE. Coverages
        # that sit at exactly zero are float64 UNDERFLOW, not truncated
        # overshoot (KG MECH-29), and they carry a float-noise-signed
        # dtheta/dxi. MEASURED on CO2 (G1, 2026-08-20): 669 of 710 states have
        # at least one at-floor coverage with dtheta/dxi < 0, spread over
        # xi in [0.0, 0.99934], so an UNGUARDED surface ratio test returns
        # exactly 0.0 and pins tau to tau_min over 94% of the bed -- the same
        # stall this file already documents for the gas ratio test. Species at
        # or below the floor are on an ACTIVE bound and are excluded, exactly
        # as `consuming` excludes fg <= floor_g below.
        #
        # COST, MEASURED on the benchmark-canonical trajectories: the bound is
        # 1-4 orders of magnitude LOOSER than the step already taken (CO2 median
        # tau_fb/tau 9.7e+01 gas and 1.9e+04 surface; ethylene 3.0e+03 and
        # 4.3e+02), and integral dxi/(alpha*tau_fb) over the whole CO2 bed is
        # 24.7, i.e. this bound alone would cross the reactor in ~25 steps
        # against circx's 710. It binds on 0.70% of CO2 steps and 0.00% of
        # ethylene steps. It is a hard bound that is affordable, not a
        # near-boundary safeguard that has to be switched on and off.
        # alpha_gas / alpha_surf are unpacked once, here, so both halves read
        # the same convention: None on a block means that block is unbounded.
        if frac_to_boundary is None:
            _a_gas = _a_surf = None
        elif isinstance(frac_to_boundary, (tuple, list)):
            _a_gas, _a_surf = frac_to_boundary
        else:
            _a_gas = _a_surf = frac_to_boundary
        if _a_surf is not None:
            _FB = jnp.float64(1e30)
            xl_now = y[nobs:-1]
            floor_l = 1e-10 * jnp.max(xl_now)
            s_live = (dxl < 0.0) & (xl_now > floor_l)
            tau_fb_l = jnp.min(jnp.where(
                s_live, xl_now / jnp.where(s_live, -dxl, 1.0), _FB))
            tau = jnp.minimum(tau, jnp.float64(_a_surf) * tau_fb_l)

        # Minimum-ratio (event) step for the surface: shorten tau so no coverage
        # crosses a simplex bound. Frozen components have dxl == 0 above and so
        # contribute +inf here -- which is exactly why freezing must precede
        # this. Without it a species sitting at 0 with a float-noise-negative
        # dxl yields -0/dxl ~ 0 and pins tau to tau_min for the rest of the
        # domain; that is the documented gas-phase crawl (macOS stalled at
        # W=0.99*t_final, Linux did not), and it is why the gas ratio test has
        # to EXEMPT already-zero species instead.
        if surface_events:
            BIG = jnp.float64(1e30)
            t_lo = jnp.where(dxl < 0.0, -xl_cur / jnp.where(dxl < 0.0, dxl, -1.0), BIG)
            t_hi = jnp.where(dxl > 0.0, (1.0 - xl_cur) / jnp.where(dxl > 0.0, dxl, 1.0), BIG)
            tau = jnp.minimum(tau, jnp.minimum(jnp.min(t_lo), jnp.min(t_hi)))

        tau = jnp.clip(tau, tau_min_nd, jnp.minimum(tau_max_nd, remaining))
        # FROZEN-CONTROLLER DIFFERENTIATION (freeze_tau).
        # The observable is DISCONTINUOUS in logk: perturbing a rate constant
        # changes the accepted step COUNT, so L(+h) - L(-h) tends to a nonzero
        # limit (measured ~6.4e-03 on CO2 component 0) instead of vanishing.
        # A central difference therefore diverges as 1/h below h ~ 1e-3, while
        # plateauing at ~1.50 for h in [3e-3, 1e-1] -- the smooth part.
        # AD differentiates the discrete map exactly, so it returns the
        # step-control response, which dominates: 2.3e+03 forward and 4.6e+03
        # reverse against a true ~1.50.
        # Freezing tau makes the map smooth in logk (a fixed step schedule) so
        # the gradient is of the TRAJECTORY, not of the controller. Forward
        # values are bit-identical either way: stop_gradient changes no number.
        if freeze_tau:
            tau = jax.lax.stop_gradient(tau)

        # Shorten tau to the first species zero-crossing (if any).
        # tau_i = -f_i / rate_i for consuming species; ∞ otherwise.
        # EXEMPT species already at (numerical) zero: once f_i is clamped at 0
        # with a float-noise-negative rate, f_i/(-r_i) ~ 0 pins tau to tau_min
        # for the rest of the domain (a platform-rounding-dependent crawl
        # observed after the CO2 depoisoning front: Linux sailed, macOS
        # stalled at W=0.99*t_final). The Euler predict clamps at 0 anyway,
        # so depleted species need no zero-crossing protection.
        fg = y[:nobs]
        floor_g = 1e-10 * jnp.max(fg)

        # ---- GAS INDEX REDUCTION on the active bound f_i >= 0 (KG MECH-65) ----
        # A depleted gas species is NOT a species whose ODE we should keep
        # integrating and differentiating. Measured on CO2 (MECH-64): CO reaches
        # exactly 0 at W/t_final = 0.947 and STAYS there to the outlet, and at
        # f = 0 its net rate is +1.16e-05 -- essentially zero, not the -10.27 it
        # carried just before. It does not cross the bound and leave; it lands on
        # it and slides along it.
        #
        # For a sliding mode the correct model is the INDEX-REDUCED one: adjoin
        # f_i = 0 as an algebraic constraint and drop its differential equation,
        # exactly as this code already does for the surface simplex. The system
        # then evolves on the reduced manifold spanned by the INACTIVE
        # constraints, and reverse mode differentiates THAT system -- which is
        # the correct object on this branch.
        #
        # This is deliberately NOT the weaker "zero the dead species' cotangent"
        # patch, which was considered and REJECTED (MECH-64): that one is only
        # valid for a tangential event where the sensitivity jump term
        # (f- - f+) dt_event/dp provably vanishes, and here f- = -10.27 != 0, so
        # it would have discarded a real term while finite differences on the
        # patched map could not detect the loss. Index reduction claims nothing
        # about the jump term; it changes which system is being differentiated.
        #
        # The numerical floor makes this an approximate active set: both the
        # primal and derivative can change. The historical quantitative claims
        # above predate the checked gas-balance reconstruction below.
        gas_active = jax.lax.stop_gradient((fg <= floor_g) & (gr1_ctrl <= 0.0))
        if gas_index_reduce:
            gr1 = jnp.where(gas_active, 0.0, gr1)
            gr1_ctrl = jnp.where(gas_active, 0.0, gr1_ctrl)

        if gas_balance_correct and gas_rows.shape[0]:
            free = (~gas_active if gas_index_reduce else jnp.ones(nobs, dtype=bool))
            # The operator depends only on a discrete active set and static
            # stoichiometry. Keep parameter/inlet dependence in the affine
            # residual live, but do not differentiate a rank-changing SVD.
            balance_inverse = jax.lax.stop_gradient(jnp.linalg.pinv(
                gas_rows * free[None, :], rtol=1e-12))

        def _gas_reconstruct(candidate):
            if not gas_balance_correct or not gas_rows.shape[0]:
                return candidate
            defect = gas_rows @ (inlet_gas - candidate)
            corrected = candidate + jnp.where(free, balance_inverse @ defect, 0.)
            # The acceptance test checks both conservation after this clip and
            # the correction size. An incompatible active set is a failure,
            # never a license to move a pinned species or apply a large repair.
            return jnp.maximum(corrected, 0.)

        consuming = (gr1_ctrl < -1e-30) & (fg > floor_g)
        # DOUBLE-WHERE: the division must see a safe denominator for the
        # unselected branch too -- where's VJP evaluates both branches, and
        # fg/(-gr1+1e-30) for a non-consuming species with gr1 within a ULP
        # of +1e-30 is ~inf, giving inf*0 = NaN in the backward pass
        # (observed: CO2 gradient all-NaN in the linux container, finite on
        # macOS -- whether any rate lands on that ULP is platform rounding).
        denom = jnp.where(consuming, -gr1_ctrl + 1e-30, 1.0)
        tau_depl = jnp.where(consuming, fg / denom, 1e30)
        # Differentiation of the zero-crossing guard is LIVE-GATED. The guard
        # carries real sensitivity while it resolves the depletion front
        # (d tau/d f_i = 1/|r_i| with |r_i| at reaction scale): cutting it
        # entirely collapses the CO2 outlet gradient from the oracle-matching
        # +34 to +2.4, because for a front-dominated observable most of the
        # parameter sensitivity IS the front location. But when the guard
        # rides a near-stalled trace species (|r_i| ~ 1e-13 float noise, a
        # platform-rounding accident: exempted on macOS, live on linux), the
        # same 1/|r_i| becomes a ~1e13 PER-STEP cotangent amplifier and the
        # reversed scan overflows within ~22 steps (measured in-container).
        # Rule: differentiate tau_depl only where the consumption rate is a
        # live reaction-scale rate; stalled-species guards are step-size DATA.
        # KKT registration: the zero-crossing guard for species i is a
        # differentiable function of f_i exactly when constraint f_i >= 0 is
        # INACTIVE, i.e. when the species is strictly interior and genuinely
        # consuming. `consuming` already encodes that (gr < 0 AND fg > floor_g),
        # so the complementarity condition needs no second gate.
        #
        # The shipped rule adds a magnitude test, (-gr) > 1e-6*max|gr|, to keep a
        # near-stalled trace species from turning d tau/d f_i = 1/|r_i| into a
        # ~1e13 per-step cotangent amplifier. That threshold is documented in
        # this file as platform-dependent (exempted on macOS, live on linux) and
        # is what overflows the reversed scan within ~22 steps.
        #
        # Both must keep the LIVE contribution: cutting tau_depl entirely
        # collapses the CO2 outlet gradient from the oracle-matching +34 to +2.4.
        live = (consuming if kkt_registration
                else consuming & ((-gr1_ctrl) > 1e-6 * jnp.max(jnp.abs(gr1_ctrl))))
        tau_depl = jnp.where(live, tau_depl, jax.lax.stop_gradient(tau_depl))
        # The rounded depletion quotient can sit above the exact face.
        # Leave a two-epsilon margin for division and multiplication
        # before advancing either gas stage. Keep tighter user limits.
        _fb = 1.0 if _a_gas is None else jnp.float64(_a_gas)
        _fb = jnp.minimum(_fb, 1.0 - 2.0 * jnp.finfo(fg.dtype).eps)
        tau = jnp.minimum(tau, _fb * jnp.min(tau_depl))
        if err_control is None:
            tau = jnp.minimum(tau, cap_in)
        if freeze_tau:
            # tau was already frozen above, but that freeze is UNDONE by the
            # min() on the line before this one: tau_depl carries a live logk
            # dependence, so the predictor step size starts responding to logk
            # again.  tau2 does not have this problem -- its freeze (below) sits
            # after its own min() -- which is why freeze_tau appeared to do
            # nothing while still leaking through the predictor.
            tau = jax.lax.stop_gradient(tau)

        # Reconstruction failures and the optional error test can both repeat
        # this trial at a shorter proposal, within a fixed retry budget.
        def _corrector(tau):
            # Euler predict
            fg_p_raw = fg + tau * gr1
            fg_p_clipped = jnp.maximum(fg_p_raw, 0.0)
            fg_p = _gas_reconstruct(fg_p_clipped)
            xl_p = jnp.maximum(y[nobs:-1] + tau * dxl, 0.0)
            xl_p = xl_p / (jnp.sum(xl_p) + 1e-30)

            # PSSH correct
            xl_c = _pssh(fg_p, xl_p)

            # Heun corrector rates
            xp_c = jnp.concatenate((fg_p / (jnp.sum(fg_p) + 1e-30), xl_c))
            gr2 = gas_source(mkm.r(mp, [xp_c, T_val]))

            # Heun average — shorten again for the averaged rates.
            # Same zero-exemption as above: a species clamped at 0 with a
            # float-noise-negative averaged rate must not zero out tau2
            # (tau2 = 0 freezes W and the scan dead-stops mid-domain).
            avg = (gr1 + gr2) / 2
            if gas_index_reduce:
                # same reduction on the corrector: a species pinned at the bound has
                # no differential equation, so it contributes no averaged rate either
                avg = jnp.where(gas_active & (avg <= 0.0), 0.0, avg)
            avg_ctrl = jax.lax.stop_gradient(avg) if ift else avg
            consuming2 = (avg_ctrl < -1e-30) & (fg > floor_g)
            denom2 = jnp.where(consuming2, -avg_ctrl + 1e-30, 1.0)   # double-where
            tau_depl2 = jnp.where(consuming2, fg / denom2, 1e30)
            # Same live-gating as tau_depl above.
            live2 = (consuming2 if kkt_registration
                     else consuming2 & ((-avg_ctrl) > 1e-6 * jnp.max(jnp.abs(avg_ctrl))))
            tau_depl2 = jnp.where(live2, tau_depl2, jax.lax.stop_gradient(tau_depl2))
            tau2 = jnp.minimum(tau, _fb * jnp.min(tau_depl2))
            # A proposal floor cannot overrule a physical boundary. The old
            # maximum(tau2, tau_min_nd) stepped past depletion and then clipped
            # the negative flow. Boundary/output-limited steps may be smaller
            # than tau_min; failure to advance is reported as STEP_UNDERFLOW.
            tau2 = jnp.minimum(tau2, remaining)
            if freeze_tau:
                tau2 = jax.lax.stop_gradient(tau2)

            fg_new_raw = fg + tau2 * avg
            fg_new_clipped = jnp.maximum(fg_new_raw, 0.0)
            fg_new = _gas_reconstruct(fg_new_clipped)
            xl_new = _pssh(fg_new, xl_c)

            # ── DIFFERENTIAL / SURFACE ERROR ESTIMATES (STRUCT-6) ──
            #
            # Two integration levels, two independent estimates, both already
            # paid for. The opt-in error controller acts on them. Gas balance
            # reconstruction has its own separately reported correction budget;
            # e_F remains the raw embedded rate estimate, not a total error bound
            # for the projected trajectory. Independent trajectory tests are
            # still required, even when both local acceptance tests pass.
            #
            #   e_F : embedded RK2(1) local truncation error of the INTEGRATED
            #         variable.  The Euler solution is fg + tau2*gr1 and the Heun
            #         solution is fg + tau2*avg, so their difference is
            #         tau2*(gr2 - gr1)/2.  Classical, and free: both slopes exist.
            #
            #   e_L : defect of the ELIMINATED variable against its own IFT
            #         prediction.  xl_cur + tau2*dxl is what the factored
            #         constraint Jacobian says the coverage will be; xl_new is
            #         where the algebraic solve actually put it.  The gap measures
            #         the failure of the linearised sensitivity over the step, and
            #         it is the term an error test on the gas alone cannot see
            #         (cond(g_theta) reaches 1e15 — MECH-25, OPEN-21).
            #
            # NOT captured by either, and deliberately so: an ACTIVE-SET change
            # inside the step invalidates dtheta*/dF itself, so no error estimate
            # detects it.  That is the fraction-to-boundary arm's job (MECH-126).
            e_F = tau2 * (gr2 - gr1) / 2.0
            e_L = xl_new - jnp.clip(y[nobs:-1] + tau2 * dxl, 0.0, 1.0)
            stage_y = jnp.concatenate((fg_p, xl_c, jnp.array([jnp.sum(fg_p)])))
            final_y = jnp.concatenate((fg_new, xl_new, jnp.array([jnp.sum(fg_new)])))
            checks = jnp.maximum(_checks(stage_y), _checks(final_y))
            # A clip must not conceal a finite overshoot of an integrated gas
            # variable. Surface predictions are only Newton starting guesses;
            # the two reconstructed surface states above are the stage states.
            negative = jnp.maximum(0., -jnp.minimum(jnp.min(fg_p_raw),
                                                   jnp.min(fg_new_raw)))
            checks = checks.at[3].set(jnp.maximum(checks[3], negative))
            reconstruction = jnp.maximum(jnp.max(jnp.abs(fg_p - fg_p_clipped)),
                                          jnp.max(jnp.abs(fg_new - fg_new_clipped)))
            checks = checks.at[6].set(reconstruction)
            return fg_new, xl_new, tau2, e_F, e_L, checks

        if err_control is None:
            first = _corrector(tau)

            def retry(_, st):
                proposal, count = st[:2]
                failed = check_status(st[-1], pssh_resid_tol, constraint_tol) != RUNNING

                def shorter(st):
                    new_tau = jnp.maximum(tau_min_nd, st[0] * .5)
                    return jax.tree_util.tree_map(
                        jax.lax.stop_gradient,
                        (new_tau, st[1] + 1.) + _corrector(new_tau))

                return cond(failed & (proposal > tau_min_nd * (1.+1e-12)),
                            shorter, lambda st: st, st)

            st = jax.lax.fori_loop(
                0, err_max_tries, retry,
                jax.tree_util.tree_map(jax.lax.stop_gradient,
                                       (tau, jnp.float64(0.)) + first))
            _n_try = st[1]
            # On a fixed retry branch this is exactly the repeated halving
            # map, with LIVE proposal/floor derivatives. Rejected Newton
            # histories carry no differentiable information beyond that map.
            tau_acc = jnp.where(_n_try > 0.,
                                jnp.maximum(tau_min_nd, tau * jnp.exp2(-_n_try)), tau)
            fg_new, xl_new, tau2, e_F, e_L, checks = cond(
                _n_try > 0., _corrector, lambda _: first, tau_acc)
            _E_acc = _E_prev_new = _cap_new = None
        else:
            # ---- ERROR-CONTROL ARM (opt-in) -----------------------------
            # STRUCT-6 says there are two integration levels; MECH-134
            # measured that only the ELIMINATED variable sees the CO2 front.
            # Both estimates are already computed above, so this arm costs
            # nothing at all until a step is actually REJECTED.
            #
            # REJECTION MEMORY (KG TRAP-35).  The mpmath oracle's own step
            # controller re-proposed a refused step size forever, pinning H
            # at 7.914e-08 while err/atol sat 7-8 decades under tolerance,
            # and discarded roughly half its compute doing it.  Here the
            # within-step shrink factor is clipped STRICTLY BELOW 1 (<= 0.9)
            # so a refused tau can never be re-proposed, and after ANY
            # rejection the cross-step growth factor is capped at 1.0
            # (Hairer & Wanner damping).
            #
            # The cross-step rule is a PI controller on log(err) rather than
            # the classical deadbeat rule (Soderlind, ACM TOMS 29(1):1-26,
            # 2003):
            #     tau_{n+1} = tau_n * safety * E_n^{-b1} * E_{n-1}^{+|b2|}
            # with b1 = 0.7/k, |b2| = 0.4/k and k = p+1 = 2 (the embedded
            # pair estimates the error of the FIRST-order Euler solution;
            # the step is advanced with the Heun value, i.e. local
            # extrapolation).  Within-step rejections use the elementary
            # deadbeat rule, which is what Soderlind recommends on the
            # rejected branch.
            #
            # tau_min and err_max_tries bound the attempted work. If the error
            # test still fails, the candidate is rejected by the outer contract
            # and the solve returns ERROR_TEST_FAILED at the last valid state.
            _rtol, _atol_g, _atol_c = err_tols[0], err_tols[1], err_tols[2]
            _safety, _fmin, _fmax = err_tols[3], err_tols[4], err_tols[5]

            def _err_ratio(fg_n, xl_n, eF_, eL_):
                Eg = jnp.max(jnp.abs(eF_) / (_atol_g + _rtol * jnp.abs(fg_n)))
                Ec = jnp.max(jnp.abs(eL_) / (_atol_c + _rtol * jnp.abs(xl_n)))
                if err_control == "gas":
                    return Eg
                if err_control == "cov":
                    return Ec
                return jnp.maximum(Eg, Ec)

            tau_p = jnp.clip(
                jnp.minimum(tau, cap_in), jnp.minimum(tau_min_nd, tau),
                jnp.minimum(tau_max_nd, remaining))
            # The PI cap depends on past errors even if tau was frozen.
            if freeze_tau:
                tau_p = jax.lax.stop_gradient(tau_p)
            _o0 = _corrector(tau_p)
            _E0 = _err_ratio(_o0[0], _o0[1], _o0[3], _o0[4])

            def _rej_cond(st):
                bad_checks = check_status(st[-1], pssh_resid_tol, constraint_tol) != RUNNING
                return (((st[1] > 1.0) | ~jnp.isfinite(st[1]) | bad_checks)
                        & (st[2] < jnp.float64(err_max_tries))
                        & (st[0] > tau_min_nd * (1.0 + 1e-12)))

            def _rej_body(st):
                tau_t, E_t = st[0], st[1]
                fac = jnp.where(jnp.isfinite(E_t),
                                jnp.clip(_safety * E_t ** (-0.5), _fmin, 0.9),
                                _fmin)
                bad_checks = check_status(st[-1], pssh_resid_tol, constraint_tol) != RUNNING
                fac = jnp.where(bad_checks, jnp.minimum(fac, .5), fac)
                tau_n = jnp.maximum(tau_min_nd, tau_t * fac)
                # A rejection creates a fresh, error-dependent predictor step.
                if freeze_tau:
                    tau_n = jax.lax.stop_gradient(tau_n)
                o = _corrector(tau_n)
                return (tau_n, _err_ratio(o[0], o[1], o[3], o[4]),
                        st[2] + 1.0) + o

            _tau_proposed = tau_p
            # A static bounded loop supports reverse AD of accepted smooth
            # branches. The previous dynamic while_loop had no reverse rule.
            _st = jax.lax.fori_loop(
                0, err_max_tries,
                lambda _, st: cond(_rej_cond(st), _rej_body, lambda x: x, st),
                (tau_p, _E0, jnp.float64(0.0)) + _o0)
            tau_acc, _E_acc, _n_try = _st[0], _st[1], _st[2]
            fg_new, xl_new = _st[3], _st[4]
            tau2, e_F, e_L = _st[5], _st[6], _st[7]
            checks = _st[8]

            _Es = jnp.maximum(_E_acc, 1e-16)
            _Ep = jnp.maximum(E_prev_in, 1e-16)
            _fac = _safety * _Es ** (-0.35) * _Ep ** (0.20)
            _fac = jnp.clip(_fac, _fmin, _fmax)
            _fac = jnp.where(_n_try > 0.0, jnp.minimum(_fac, 1.0), _fac)
            _cap_new = jnp.clip(tau_acc * _fac, tau_min_nd, tau_max_nd)
            _E_prev_new = _Es

        y_out = jnp.concatenate((fg_new, xl_new, jnp.array([jnp.sum(fg_new)])))
        W_out = jnp.where(tau2 >= remaining, target, W + tau2)
        trial_status = check_status(checks, pssh_resid_tol, constraint_tol)
        if err_control is not None:
            trial_status = jnp.where(
                (trial_status == RUNNING) & (~jnp.isfinite(_E_acc) | (_E_acc > 1.)),
                int(SolveStatus.ERROR_TEST_FAILED), trial_status)
        trial_status = jnp.where(
            (trial_status == RUNNING) & (~jnp.isfinite(tau2) | (W_out <= W)),
            int(SolveStatus.STEP_UNDERFLOW), trial_status)
        if err_control is None:
            # Retain a refused proposal's reduction across outer steps
            # (TRAP-35). With no rejection cap_in stays at tau_max, preserving
            # the unconstrained proposal. After recovery, allow bounded growth.
            next_cap = jnp.where(_n_try > 0., tau_acc,
                                 jnp.minimum(tau_max_nd, 2. * cap_in))
            return (y_out, W_out, jnp.float64(1.), next_cap,
                    e_F, e_L, jnp.stack([jnp.float64(0.), _n_try, tau2, tau_acc, tau]),
                    checks, trial_status)
        # [E_accepted, n_rejections, tau_realized, tau_accepted_proposal,
        #  tau_first_proposal] -- the controller's own record, so a null result
        # can be told apart from an inert arm, and so the TRAP-35
        # rejection-memory rule is TESTABLE: every retry shrinks by at most
        # 0.9, hence after n rejections the accepted proposal must be
        # <= 0.9^n * the first proposal, unless it hit the tau_min floor.
        ectl = jnp.stack([_E_acc, _n_try, tau2, tau_acc, _tau_proposed])
        return (y_out, W_out, _E_prev_new, _cap_new,
                e_F, e_L, ectl, checks, trial_status)

    def step(carry, _):
        def advance(carry):
            y, W, Ep, cap, _, max_checks, failed_checks, attempts = carry
            args = (y, W, Ep, cap)
            yn, Wn, Epn, capn, eF, eL, ectl, checks, status = _active(args)
            accepted = status == RUNNING
            status = jnp.where(accepted & (Wn >= 1.), int(SolveStatus.SUCCESS), status)
            new_carry = (
                jnp.where(accepted, yn, y), jnp.where(accepted, Wn, W),
                jnp.where(accepted, Epn, Ep), jnp.where(accepted, capn, cap), status,
                jnp.where(accepted, jnp.maximum(max_checks, checks), max_checks),
                jnp.where(accepted, failed_checks, checks), attempts + 1,
            )
            return new_carry, (eF, eL, ectl, checks, accepted, jnp.array(True))

        def inactive(carry):
            return carry, (jnp.zeros(nobs), jnp.zeros(y0_nd.shape[0] - nobs - 1),
                           jnp.zeros(5), jnp.zeros(len(CHECK_NAMES)),
                           jnp.array(False), jnp.array(False))

        carry_n, record = cond(carry[4] == RUNNING, advance, inactive, carry)
        eF, eL, ectl, checks, accepted, attempted = record
        y_new, W_new = carry_n[:2]
        if diagnostics:
            return carry_n, (y_new, W_new, accepted, attempted, ectl[1], eF, eL, ectl, checks)
        return carry_n, (y_new, W_new, accepted, attempted, ectl[1])

    # PROJECT THE INLET ONTO THE PSSH MANIFOLD BEFORE STEPPING.
    #
    # _rates_and_jac builds gas_rates from the coverages CARRIED IN, with no
    # PSSH solve of its own. From step 1 on that is correct and deliberate --
    # the previous step ended with _pssh, so the incoming theta is already on
    # the manifold. At step 0 it is only correct if the CALLER happened to warm
    # start at these exact parameters.
    #
    # When it is not, theta(0) is off-root, the fast adsorption/desorption terms
    # in M_gas @ r do not cancel, and the first steps consume gas at a rate set
    # by the unbalanced fast reactions rather than by the slow chemistry. On
    # ethylene at logk0 + 0.1 in one component the implied gas rate is ~103
    # against a converged ~1.5, and the reactor loses 2.3 percent of its C2H4
    # before xi = 1e-4. That error is created entirely in the initial transient
    # and then simply rides along: the trajectory is 2.27e-2 off at xi = 1e-4
    # and 3.9e-2 off at the outlet.
    #
    # This is invisible at logk0 -- which is where every benchmark in this repo
    # runs -- because y0 is warm started at logk0 and theta(0) IS the root. It
    # appears as soon as the parameters move off that point, i.e. under exactly
    # the parameter estimation and sensitivity workloads the solver is for.
    # Measured against an independent SciPy Radau + NumPy Newton oracle, the
    # ethylene conversion error at logk0 +/- 0.1 in component 20 goes from
    # +2.5630e-2 / -2.2936e-2 to -1e-6 / -1e-6 with this projection in place.
    # At logk0 it is a no-op to 6 digits (0.353043 either way) and it costs one
    # PSSH solve out of ~650.
    projected = cond(
        input_valid,
        lambda y: jnp.concatenate((y[:nobs], _pssh(y[:nobs], y[nobs:-1]), y[-1:])),
        lambda y: y, y0_nd)
    initial_checks = _checks(projected)
    initial_status = jnp.where(
        input_valid, check_status(initial_checks, pssh_resid_tol, constraint_tol),
        int(SolveStatus.INVALID_INPUT)).astype(jnp.int32)
    initial_valid = initial_status == RUNNING
    # No valid state exists if the inlet reconstruction fails. Preserve the
    # supplied state in that case and make valid_mask entirely false.
    y0_nd = jnp.where(initial_valid, projected, y0_nd)
    _carry0 = (
        y0_nd, jnp.float64(0.), jnp.float64(1.), jnp.float64(tau_max_nd), initial_status,
        jnp.where(initial_valid, initial_checks, jnp.zeros(len(CHECK_NAMES))),
        jnp.where(initial_valid, jnp.zeros(len(CHECK_NAMES)), initial_checks), jnp.int32(0),
    )
    final, history = scan(step, _carry0, jnp.arange(budget))
    y_f, W_f, _, _, status, max_checks, failed_checks, attempts = final
    ys, Ws, accepted, attempted, retries = history[:5]
    ys = jnp.concatenate([y0_nd[None, :], ys])
    Ws = jnp.concatenate([jnp.array([0.0]), Ws])
    status = jnp.where(status == RUNNING, int(SolveStatus.MAX_STEPS), status)
    contract = dict(status=status, success=status == int(SolveStatus.SUCCESS),
                    valid_mask=jnp.concatenate((initial_valid[None], accepted)),
                    attempted_mask=jnp.concatenate((jnp.array([False]), attempted)),
                    n_attempts=attempts, n_retries=jnp.sum(retries).astype(jnp.int32),
                    n_trials=attempts+jnp.sum(retries).astype(jnp.int32),
                    n_corrector_evaluations=(attempts+jnp.sum(retries).astype(jnp.int32)
                                            + (jnp.sum(retries > 0) if err_control is None else 0)),
                    max_checks=max_checks, failed_checks=failed_checks)
    if diagnostics:
        eF, eL, ectl, checks = history[5:]
        eF = jnp.concatenate([jnp.zeros((1,) + eF.shape[1:]), eF])
        eL = jnp.concatenate([jnp.zeros((1,) + eL.shape[1:]), eL])
        ectl = (None if err_control is None else
                jnp.concatenate([jnp.zeros((1,) + ectl.shape[1:]), ectl]))
        contract['trial_checks'] = jnp.concatenate((initial_checks[None, :], checks))
        contract['retry_counts'] = jnp.concatenate((jnp.zeros(1), retries)).astype(jnp.int32)
        return y_f, W_f, ys, Ws, eF, eL, ectl, contract
    return y_f, W_f, ys, Ws, contract


def solve(mkm, mparams, y0, t_final,
          P, T, rhoa=1e14, NA=6.022e23,
          max_dxg=1e-2, max_dxl=0.01, max_rel_dxg=1e-2,
          budget=500, n_iter=1,
          tau_min=0.1, tau_max=5e4,
          warmstart=False, warmstart_iter=15,
          second_order=False, pssh_resid_tol=1e-6, diagnostics=False,
          dd_polish=0, chord=False, ift=False, backend="qb", gas_index_reduce=True, remat=False,
          stepper="heun_pssh", surface_events=False, kkt_registration=False,
          freeze_tau=False, frac_to_boundary=None,
          err_control=None, err_rtol=1e-6, err_atol_gas=1e-10,
          err_atol_cov=1e-6, err_max_tries=8, err_safety=0.9,
          err_fac_min=0.2, err_fac_max=5.0, constraint_tol=1e-8, saveat=None,
          balance_polish=2, gas_balance_correct=True, steady_gas_rates=False):
    """Integrate PFR with circx (nondimensionalized QB formulation).

    Args:
        mkm: pssh model instance
        mparams: [logk]
        stepper: marching scheme. Only ``"heun_pssh"`` (Heun predictor-
            corrector with SVD-projected Newton PSSH) is implemented; it is
            the default and the sole benchmarked circx scheme. Reserved as an
            extension point for future schemes.
        backend: rate/Jacobian backend, ``"qb"`` (QB-structured monomial
            evaluation, default) or ``"powerlaw"``.
        chord: reuse the factored PSSH Jacobian across corrections (chord
            Newton) instead of refactoring each iteration.
        ift: use the implicit root VJP for the projected surface solve.
            The subsequent fixed-count balance polish remains differentiable.
        y0: [F_gas, θ_surf, F_total] — physical units
        t_final: reactor length (g catalyst)
        P: pressure (Pa)
        T: temperature (K)
        max_dxg: max ABSOLUTE gas flow change per step (mol/s). NOTE: vacuous
            when all flows are tiny (e.g. q≈1 SCCM); the relative control below
            is what enforces accuracy in that regime.
        max_rel_dxg: max RELATIVE (fractional) gas change per step. This is the
            accuracy/truncation-error control. 1e-2 = 1% per step. Lower → finer
            steps → more accurate (and slower). The fix for trace-feed under-
            resolution (CO2): with only the absolute max_dxg the step pinned to
            tau_max and the CO2 conversion was a 4-step artifact.
        surface_events: if True, freeze coverages that sit at a simplex bound
            heading outward (dtheta := 0, the KKT statement) and shorten tau by
            a minimum-ratio test so no coverage crosses a bound. Default False
            preserves the shipped behaviour, which TRUNCATES the overshoot via
            jnp.maximum(..., 0.0) -- an implicit active set with an
            uncontrolled O(tau) error. See KG MECH-28.
        frac_to_boundary: None, a single alpha in (0, 1] applied to BOTH
            blocks, or a pair ``(alpha_gas, alpha_surf)`` with None on either
            entry disabling that block. THE TWO BLOCKS ARE NOT THE SAME OBJECT
            and the pair form exists because of it: the gas flows are genuinely
            INTEGRATED, so a fraction-to-boundary bound on them is a real
            positivity statement; the coverages are NOT -- they are the PSSH
            root, re-solved from scratch each step and normalised onto the
            simplex, so theta is interior by construction and the bound
            enforces nothing there. MEASURED CONSEQUENCE (G1, CO2, 2026-08-20):
            with the surface half active and tau_min lowered so it is no longer
            masked by the step floor, the integration STALLS at xi = 0.9923 --
            a coverage sitting just above its floor is stiffly slaved to the
            fast manifold (KG MECH-27), so theta_i/|dtheta_i/dxi| collapses to
            6.7e-08 while theta_i itself barely moves, and the bound
            reintroduces exactly the fast timescale the PSSH split exists to
            remove. Use alpha on the gas block; leave the surface block None
            unless you have measured otherwise for your mechanism.
            The full form is an alpha in (0, 1] enabling
            tau <= alpha * min_i x_i/|dx_i/dxi| --
            tau <= alpha * min_i x_i/|dx_i/dxi| over components that are
            strictly decreasing AND above their underflow floor, with
            dtheta/dxi the exact IFT sensitivity already computed for the
            predictor warm start. alpha = 0.999 is the value REF-14 measured
            against. The default gas cap reserves two machine epsilons
            below alpha = 1 for the rounded zero-crossing
            test. Surface events remain optional.
            See the block comment in the step body for the positivity argument
            (KG MECH-121), the measured cost, and why the floor exemption is
            required rather than optional.
        err_control: OPT-IN error control. All paths enforce and can retry the
            reconstruction/feasibility contract. With None, the estimated
            Euler-to-Heun correction limits the proposed step without
            an error rejection test. Its target is 1e-4 times the largest
            absolute gas flow.
            This estimate uses the local PSSH tangent. It does not override
            tau_min or bound the accumulated error.
            "gas" limits tau by the
            embedded RK2(1) truncation estimate of the INTEGRATED variable
            alone (which is what an embedded Heun pair by itself gives);
            "cov" limits it by the defect of the ELIMINATED variable against
            its own IFT prediction; "both" takes the max. The three settings
            exist so the STRUCT-6 decomposition can be tested rather than
            assumed: MECH-134 measured that at the CO2 front the coverage
            term rises 4.3 decades where the gas term rises 0.7.
            Accept/reject uses a static bounded loop inside one scan step.
            An exhausted retry budget never overrides a failed error test.
        err_rtol, err_atol_gas, err_atol_cov: the error test is
            max|e| / (atol + rtol*|state|) <= 1, applied separately to the two
            levels. err_atol_gas is in NONDIM gas units (the state sums to 1),
            err_atol_cov in coverage units.
        err_max_tries: maximum retries per step for reconstruction/constraint
            failures as well as enabled error tests. At this limit or tau_min,
            a still-invalid candidate returns its failure status without advancing.
        tau_min: floor for ordinary step proposals and error retries. Gas
            boundaries and requested output points can require a smaller
            accepted step; the floor never permits stepping through a bound.
        err_safety, err_fac_min, err_fac_max: PI-controller safety factor and
            growth limiter.
        max_dxl: max coverage change per step
        budget: max scan steps
        n_iter: PSSH Newton iterations per correction
        warmstart: if True (default False), run ``warmstart_y0`` on the
            input state before the scan loop so the initial surface
            coverages are at PSSH equilibrium with the inlet gas
            composition. Skip when the caller has already warmstarted
            (e.g. with a cached z0 from a previous run) and wants to
            avoid the extra warm-start work. The scan always projects the inlet
            at the current parameters and validates that reconstruction.
        warmstart_iter: Newton iterations for the inlet PSSH solve
            (default 15, passed as ``n_iter`` to ``warmstart_y0``).
        second_order: if True, use second-order Newton (full Hessian)
            for the inner PSSH correction. Escapes dead-end surface
            basins at the cost of ~10x slower JIT compilation.

        pssh_resid_tol: maximum relative surface balance residual, scaled for
            each species by its gross production plus consumption. Checked at
            the inlet and both reconstructed stages of each accepted step.
        balance_polish: fixed number of direct species-balance Newton steps
            after the projected solve (default 2). Uses the same rate law and
            per-pool site closure with row equilibration to resolve weak
            balances. Zero preserves the historical corrector for diagnostic
            comparisons, while still enforcing the acceptance contract.
        gas_balance_correct: reconstruct each gas proposal in the affine
            stoichiometric conservation space before solving its surface
            root. Correction uses unpinned gas components only and is limited
            by constraint_tol. Both the correction and remaining conservation
            defect are checked. This is a bounded numerical balance correction,
            not a generic inequality/KKT or event-sensitivity solver.
        steady_gas_rates: opt-in weighted reconstruction of each gas source in
            the mechanism's PSSH conservation space. Gives less weight to gas
            balances with large gross directional flux and retains all surface,
            conservation and feasibility checks at the reconstructed stages.
        constraint_tol: absolute tolerance in nondimensional inlet-flow and
            site-capacity units for bounds, site sums, total-flow closure and
            stoichiometric gas invariants. Also limits gas clipping magnitude.
        saveat: optional nondecreasing one-dimensional array of physical
            catalyst-mass coordinates in [0, t_final]. These become step
            endpoints with PSSH reconstruction and checking, including when
            closer than tau_min. Adds ``save_Ws``, ``save_ys``, ``save_mask``.
            Unreached/invalid samples are NaN with a false mask. This is not
            dense interpolation; requesting more points can change the mesh.

    Returns:
        A JAX-compatible dictionary. ``success`` requires the complete extent
        and all enabled acceptance tests. ``status`` is a numeric SolveStatus.
        On failure, ``y_final``/``W_final`` retain the last accepted state;
        a failed inlet has no valid state (all of ``valid_mask`` is false).
        ``ys``/``Ws`` retain fixed budget+1 shapes. Only ``valid_mask`` rows are
        trajectory samples; rejected/padded rows repeat the last state.
        ``max_checks`` covers accepted stages, ``failed_checks`` the terminal
        failed trial. ``attempted_mask`` identifies diagnostic trial rows,
        including a rejected terminal trial. Absolute surface rate residuals
        are rescaled to mol/(s g catalyst); other checks are dimensionless.
        This is a numerical PSSH/feasibility contract, not a trajectory-error
        bound or a proof of an exact slow invariant manifold. With err_control
        unset there is no embedded time-error acceptance test.
        The embedded gas-rate estimate and gas-reconstruction correction use
        separate budgets; err_rtol is not a total trajectory-error guarantee.
        ``n_trials`` counts all corrector attempts, including ``n_retries``;
        diagnostic ``retry_counts`` gives the count for each outer scan row.
        ``n_corrector_evaluations`` also includes the accepted-state reevaluation
        after constraint-only retries. That reevaluation avoids storing rejected
        Newton histories for AD and rechecks the actual state being accepted.

        Optional host-only DD post-polish, computed only after success, is returned separately as
        ``y_final_polished``, ``dd_checks`` and ``dd_success``; it never replaces
        the checked trajectory or hides an earlier failure.

    gas_index_reduce : bool, default True
        Index-reduce the gas phase on the active bound f_i >= 0. Once a species
        reaches the bound and slides along it, its differential equation is
        dropped and the system evolves on the manifold of INACTIVE constraints
        (KG MECH-65). Needed for a correct adjoint past a depletion front: with
        it off, the CO2 plateau adjoint is 5.19e-03 against a true slope of ~0,
        and off-nominal AD/FD can carry the WRONG SIGN. It also protects against
        the remat failure below. NOT primal-neutral, contrary to an earlier note
        here: the mask fires at f_i <= 1e-10*max(f), not at f_i == 0, so the
        species also leaves the tau minimum-ratio test and the trajectory moves
        by ~1e-4 off-nominal.
    remat : bool, default False
        Wrap the scan body in jax.checkpoint. OFF by default because it makes
        REVERSE-mode AD wrong (KG MECH-67): rematerialisation recomputes the
        forward during the backward pass, and this body branches on boundary
        predicates, so a last-bit difference flips a discrete decision and the
        adjoint linearises about a different configuration. Measured on CO2
        component 2: remat=True gives reverse 34.3716 against forward 38.5228
        and a central-FD 38.4825; worst component is 1132% out and two are
        sign-reversed. Forward-mode AD is unaffected (remat is reverse-only).
        Turn it ON only for memory-bound runs that do not differentiate: the
        gradient cost saved is ~1.5x at budget 4000 but ~16x at budget 40000,
        with 2.2-3.5x peak memory.
    """
    if stepper != "heun_pssh":
        raise ValueError(
            f"unknown stepper {stepper!r}; only 'heun_pssh' is implemented"
        )
    if backend not in ("qb", "powerlaw"):
        raise ValueError("backend must be 'qb' or 'powerlaw'")
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not isinstance(n_iter, int) or n_iter < 0:
        raise ValueError("n_iter must be a nonnegative integer")
    if not isinstance(err_max_tries, int) or err_max_tries < 0:
        raise ValueError("err_max_tries must be a nonnegative integer")
    if not isinstance(balance_polish, int) or balance_polish < 0:
        raise ValueError("balance_polish must be a nonnegative integer")
    nobs = mkm.nobs
    y0 = jnp.asarray(y0, dtype=jnp.float64)
    if y0.shape != (mkm.M.shape[0] + 1,):
        raise ValueError("y0 must contain gas flows, all coverages and total flow")
    positive = jnp.asarray([t_final, P, T, rhoa, NA, max_dxg, max_dxl,
                            max_rel_dxg, tau_min, tau_max, pssh_resid_tol,
                            constraint_tol], dtype=jnp.float64)
    input_valid = (jnp.all(jnp.isfinite(y0)) & jnp.all(y0 >= 0.)
                   & (jnp.sum(y0[:nobs]) > 0.)
                   & (jnp.abs(y0[-1] - jnp.sum(y0[:nobs]))
                      <= constraint_tol * jnp.sum(y0[:nobs]))
                   & jnp.all(jnp.isfinite(mparams[0]))
                   & jnp.all(jnp.isfinite(positive)) & jnp.all(positive > 0.)
                   & (tau_min <= tau_max))
    if err_control is not None:
        error_options = jnp.asarray([err_rtol, err_atol_gas, err_atol_cov,
                                     err_safety, err_fac_min, err_fac_max])
        input_valid &= (jnp.all(jnp.isfinite(error_options))
                        & (err_rtol >= 0.) & (err_atol_gas > 0.) & (err_atol_cov > 0.)
                        & (err_safety > 0.) & (err_safety <= 1.)
                        & (err_fac_min > 0.) & (err_fac_min <= .9)
                        & (err_fac_max >= 1.))

    # === Warmstart the surface to PSSH equilibrium at the inlet ===
    if warmstart:
        y0 = cond(input_valid,
                  lambda y: warmstart_y0(mkm, mparams, y, P=P, T=T,
                                         n_iter=warmstart_iter, use_while=True),
                  lambda y: y, y0)

    # === Nondimensionalize ===
    P_bar = jnp.float64(P / 1e5)
    F_ref = jnp.sum(y0[:nobs])
    # Safe scaling permits an INVALID_INPUT result under jit without first
    # dividing by zero. It does not turn the invalid state into a valid one.
    F_ref = jnp.where(jnp.isfinite(F_ref) & (F_ref > 0.), F_ref, 1.)
    W_ref = jnp.float64(t_final)
    W_scale = jnp.where(jnp.isfinite(W_ref) & (W_ref > 0.), W_ref, 1.)

    gas_orders = jnp.sum((-mkm.M[:nobs, :]) * (mkm.M[:nobs, :] < 0), axis=0)
    alpha = W_scale * rhoa / (NA * F_ref)
    logk_nd = mparams[0] + gas_orders * jnp.log(P_bar) + jnp.log(alpha)

    y0_nd = jnp.concatenate((y0[:nobs] / F_ref, y0[nobs:-1], y0[-1:] / F_ref))
    max_dxg_nd = max_dxg / F_ref
    tau_min_nd = tau_min / W_scale
    tau_max_nd = tau_max / W_scale
    if saveat is None:
        output_points = jnp.ones(1, dtype=jnp.float64)
    else:
        saveat = jnp.asarray(saveat, dtype=jnp.float64)
        if saveat.ndim != 1:
            raise ValueError("saveat must be a one-dimensional array")
        input_valid &= (jnp.all(jnp.isfinite(saveat)) & jnp.all(saveat >= 0.)
                        & jnp.all(saveat <= W_ref) & jnp.all(jnp.diff(saveat) >= 0.))
        output_points = jnp.concatenate((saveat / W_scale, jnp.ones(1)))

    # === Call cached JIT function ===
    if err_control not in (None, "gas", "cov", "both"):
        raise ValueError(
            f"unknown err_control {err_control!r}; use None, 'gas', 'cov' or 'both'")
    _err_tols = (jnp.zeros(0) if err_control is None else
                 jnp.array([err_rtol, err_atol_gas, err_atol_cov,
                            err_safety, err_fac_min, err_fac_max],
                           dtype=jnp.float64))
    _sc_out = _scan_solve(
        mkm, n_iter, budget, nobs, second_order, bool(chord), bool(ift), str(backend),
        bool(surface_events), bool(kkt_registration), bool(freeze_tau),
        bool(gas_index_reduce), bool(remat),
        (None if frac_to_boundary is None
         else tuple(frac_to_boundary) if isinstance(frac_to_boundary, (tuple, list))
         else float(frac_to_boundary)),
        y0_nd, logk_nd, mkm.M, mkm.A, jnp.float64(T),
        max_dxg_nd, max_dxl, tau_min_nd, tau_max_nd, jnp.float64(max_rel_dxg),
        bool(diagnostics),
        (None if err_control is None else str(err_control)),
        _err_tols, int(err_max_tries), jnp.float64(pssh_resid_tol),
        jnp.float64(constraint_tol), input_valid, output_points, balance_polish,
        bool(gas_balance_correct), bool(steady_gas_rates))
    _ectl = None
    if diagnostics:
        y_f, W_f, ys, Ws, _eF, _eL, _ectl, contract = _sc_out
    else:
        y_f, W_f, ys, Ws, contract = _sc_out

    # === Rescale to physical units ===
    s = jnp.ones(y0.shape[0]).at[:nobs].set(F_ref).at[-1].set(F_ref)
    result = {
        'y_final': y_f * s,
        'W_final': W_f * W_scale,
        'ys': ys * s[None, :],
        'Ws': Ws * W_scale,
        'n_steps': jnp.sum(jnp.diff(Ws) > 0),
    }
    check_scale = jnp.ones(len(CHECK_NAMES)).at[1].set(F_ref / W_scale)
    for key in ('max_checks', 'failed_checks'):
        values = contract.pop(key) * check_scale
        result[key] = dict(zip(CHECK_NAMES, values))
    if diagnostics:
        result['trial_checks'] = contract.pop('trial_checks') * check_scale[None, :]
    result.update(contract)
    if saveat is not None:
        points = saveat / W_scale
        indices = jnp.minimum(jnp.searchsorted(Ws, points, side='left'), budget)
        mask = result['valid_mask'][indices] & (Ws[indices] == points)
        result['save_Ws'] = saveat
        result['save_ys'] = jnp.where(mask[:, None], result['ys'][indices], jnp.nan)
        result['save_mask'] = mask
    if diagnostics:
        # Inert by construction: nothing above reads these.  err_gas is the
        # embedded RK2(1) truncation estimate on the INTEGRATED variable;
        # err_cov is the defect of the ELIMINATED variable against its own
        # IFT prediction (STRUCT-6).  Rescaled to physical gas units so the
        # caller can form err/(atol + rtol*|F|) directly.
        result['err_gas'] = _eF * F_ref
        result['err_cov'] = _eL
        if _ectl is not None:
            # columns (nondim): [E_acc, n_rejections, tau_realized,
            #   tau_accepted_proposal, tau_first_proposal]
            result['err_ctrl'] = _ectl

    # === DD post-polish (optional) ===
    if dd_polish > 0 and bool(result['success']):
        import numpy as _np
        from circx.mkm.dd_polish import dd_pssh_polish
        n_surf = len(mkm.sps) - nobs
        yf = _np.array(result['y_final'])
        gas_f = yf[:nobs]
        theta_f = yf[nobs:nobs + n_surf]
        F_total = _np.sum(gas_f)
        p_gas = gas_f / max(F_total, 1e-300) * float(P / 1e5)
        xp = dd_pssh_polish(mkm, mparams, p_gas, theta_f, n_iter=dd_polish)
        polished = jnp.asarray(_np.concatenate([gas_f, xp['theta'], [F_total]]))
        checks = state_checks(mkm, polished / s, logk_nd, jnp.float64(T),
                              gas_conservation_rows(mkm), y0_nd[:nobs])
        result['y_final_polished'] = polished
        result['dd_checks'] = dict(zip(CHECK_NAMES, checks * check_scale))
        result['dd_success'] = check_status(checks, pssh_resid_tol, constraint_tol) == RUNNING
        result['dd_pssh'] = xp['pssh']

    return result
