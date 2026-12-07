"""General-order rate backend and quadratic helpers for circx's PSSH Newton.

This module provides a drop-in replacement for ``pssh._analytical_dr_dx``:
it computes the per-reaction rate vector ``r`` and its state-Jacobian
``dr/dx`` from gas and surface monomials, while keeping rate constants ``k`` live from
``mparams`` (so autodiff wrt log-k is preserved).

Why this shape.  circx's ``_pssh_newton_core`` consumes ``(dr_dx, r)`` and
applies the SVD-derived constraint matrices ``mkm.A`` / ``mkm.B`` in
*reaction* space, then the reduced-coordinate site-balance closure, the
rank-safe solve, and the IFT adjoint.  By producing the SAME ``(dr_dx, r)``
via the tensor form, the H-tensor inherits ALL of that machinery unchanged
-- there is no hand-coded projection here (that would violate the "use the
circx SVD routines" rule): the projection is exactly circx's ``mkm.A`` /
``mkm.B``, applied downstream.

Key identity (validated to ~1e-16 in the design notes): with
``r_j = k_j * prod_gas p^{G_jg} * prod_surf theta^{A_js}``,

    r          = k * gasfactor(p) * mono(theta)
    dr/dtheta_l = k * gasfactor(p) * dmono(theta)/dtheta_l
                 + r * dlog(k)/dtheta_l

The E-tensors (surface reactant structure), the gas-order matrix ``G`` and
the net stoichiometry are all parameter-independent; only ``k`` flows from
``mparams`` at eval time. The general backend supports higher-order surface
monomials and coverage-dependent interactions. Both gas and surface Jacobian
rows are returned: the surface solve uses the latter, and the coupled predictor
uses both. The gas-folded quadratic and fast constant-coefficient helpers have
narrower contracts, checked at construction.

Author: Gabriel S. Gusmao (Georgia Tech)
"""

import jax.numpy as jnp
from jax import lax
from jax.lax import Precision

from circx.mkm.htensor import (
    build_ktensor_general,
    _ktensor_general_mono,
)


def build_qb_backend(mkm):
    """Build the parameter-independent H-tensor structure for ``mkm``.

    The returned struct holds the surface E-tensors (E1s/E2s/E3s + sparse
    orders >= 4), the gas-order matrix G, ``order0`` and ``Msurf``.  Rate
    constants are NOT frozen into it -- ``k`` is supplied live at eval time
    by :func:`qb_dr_dx`, so gradients wrt log-k are preserved.

    Args:
        mkm: a ``pssh`` model instance (uses ``mkm.M`` and ``mkm.nobs``).

    Returns:
        struct: pytree consumed by :func:`qb_dr_dx`.
    """
    # Pure-numpy build (concrete data only) so this is safe to call at trace
    # time inside a jitted scan without creating tracers.  k_vals is a
    # placeholder; qb_dr_dx / qb_rate override k live from mparams.
    import numpy as _np
    M = _np.asarray(mkm.M, dtype=_np.float64)
    nobs = int(mkm.nobs)
    struct = build_ktensor_general(M, _np.ones(M.shape[1]), nobs)
    # Surface reactant-order matrix for the order-agnostic log-space monomial
    # (exp(A_surf @ log theta)) -- avoids the dense order-d E-tensor einsum.
    struct['Asurf'] = jnp.asarray(_np.maximum(-M[nobs:, :], 0.0).T)   # (n_rxn, n_surf)
    return struct


def _gasfactor(struct, p_gas):
    """gasfactor_j(p) = prod_g p_gas[g]^{G[j,g]}, with a zero-pressure guard.

    Same log-space accumulation as ``ktensor._ktensor_general_coef`` but
    WITHOUT the k factor (k is applied separately, live from mparams).
    """
    P = Precision.HIGHEST
    G = struct['G']
    p_gas = jnp.asarray(p_gas, dtype=jnp.float64)
    logp = jnp.where(p_gas > 0.0, jnp.log(jnp.maximum(p_gas, 1e-300)), 0.0)
    log_gasfactor = jnp.dot(G, logp, precision=P)                    # (n_cols,)
    zero_gas = jnp.any((G > 0.0) & (p_gas[None, :] <= 0.0), axis=1)
    return jnp.where(zero_gas, 0.0, jnp.exp(log_gasfactor))


def _dmono(struct, theta):
    """d(mono_j)/d(theta_l) per column (n_cols, n_surf), all surface orders."""
    P = Precision.HIGHEST
    dmono = struct['E1s']                                             # order 1
    dmono = dmono + 2.0 * jnp.einsum('jlm,m->jl', struct['E2s'], theta,
                                     precision=P)                     # order 2
    dmono = dmono + 3.0 * jnp.einsum('jlmn,m,n->jl', struct['E3s'], theta, theta,
                                     precision=P)                     # order 3
    for d, (cols, ms) in struct['sparse'].items():                   # orders >= 4
        for pos in range(d):
            keep = [q for q in range(d) if q != pos]
            if keep:
                others = jnp.prod(theta[ms[:, keep]], axis=1)
            else:
                others = jnp.ones(ms.shape[0], dtype=jnp.float64)
            dmono = dmono.at[cols, ms[:, pos]].add(others)
    return dmono


def qb_dr_dx(mkm, struct, mparams_shifted, x_full, theta):
    """H-tensor analogue of ``pssh._analytical_dr_dx``.

    Computes the per-reaction rate ``r`` and its state-Jacobian ``dr/dx``
    from the tensor polynomial, with LIVE ``k`` from ``mparams_shifted``.
    Matches ``_analytical_dr_dx``'s return contract exactly:

        dr_dx: (n_species, n_rxn)   -- gas and surface derivatives.
        r:     (n_rxn,)             -- full per-reaction rate.

    Args:
        mkm: model instance (for ``mkm.k`` and ``mkm.nobs``).
        struct: output of :func:`build_qb_backend`.
        mparams_shifted: model params with the log-k max-shift already applied
            (same convention as ``_pssh_newton_core``).
        x_full: (n_species,) full state [gas; surface].
        theta: temperature argument forwarded to ``mkm.k``; the current surface
            coverages are in ``x_full[nobs:]``.

    Returns:
        (dr_dx, r)
    """
    P = Precision.HIGHEST
    nobs = int(mkm.nobs)

    # Live rate constants k_j from mparams (differentiable wrt log-k).
    k = mkm.k(mparams_shifted, [x_full, theta])                      # (n_rxn,)

    # The rate's SURFACE coverage is the current iterate x_full[nobs:] (=
    # mkm.sxl(xl) in the Newton loop), NOT the vestigial outer `theta`
    # argument (mkm.f uses only x_full).  Using `theta` here would freeze the
    # monomial at the warm-start and break the iteration.
    theta_surf = x_full[nobs:]
    p_gas = x_full[:nobs]
    gasfac = _gasfactor(struct, p_gas)                               # (n_rxn,)
    coef = k * gasfac                                                # (n_rxn,)

    # Order-AGNOSTIC log-space monomial (no dense order-d einsum): the whole
    # order-7 slowdown was the dense E-tensor contraction; exp(A_surf @ log th)
    # is O(n_rxn * n_surf) at any order.
    Asurf = struct['Asurf']                                          # (n_rxn, n_surf)
    mono = _logspace_mono(Asurf, theta_surf)                         # (n_rxn,)
    r = coef * mono                                                  # (n_rxn,)

    # SURFACE rows: power rule dr_j/dtheta_l = r_j * A_surf[j,l] / theta_l.
    # At theta_l = 0 with A_surf = 1 this is 0/0; _analytical_dr_dx resolves
    # it with an eps-FLOOR (rate at floored theta), giving the finite limit
    # k*prod_{m!=l}(...).  Replicate exactly: use r_eps / theta_eps uniformly
    # (equals the true derivative for theta >> eps, the finite value below).
    eps = 1e-30
    th_eps = jnp.maximum(theta_surf, eps)
    r_eps = coef * _logspace_mono(Asurf, th_eps)                     # (n_rxn,)
    dr_dsurf = (r_eps[:, None] * Asurf) / th_eps[None, :]            # (n_rxn, n_surf)
    if mkm.interaction is not None:
        # k changes with coverage, including species absent from a reaction's
        # reactant monomial. Use the actual rate here, not its boundary floor.
        dr_dsurf = dr_dsurf + r[:, None] * mkm.interaction.dlnk_dtheta()

    # GAS rows: dr_j/dp_g = r_j * G[j,g] / p_g.  Needed by the circx
    # PREDICTOR (_rates_and_jac uses the gas columns J_lg = A @ gas-rows to
    # move theta with the gas step); zeroing them silently breaks the
    # warm-start and sends front-sensitive cases (CO2) into a different
    # basin.  eps-guarded division matches pssh._analytical_dr_dx.
    G = struct['G']                                                  # (n_rxn, nobs)
    # Same 0/0 resolution as the SURFACE rows above, which this branch was
    # missing.  At p_g = 0 with G[j,g] = 1 the naive r_j * G / p_g is 0/0: r_j
    # is ALREADY zero because gasfactor contains p_g^G[j,g], so dividing the
    # unfloored r by a p_safe of 1.0 returns 0 instead of the finite limit
    # k_j * prod_{l != g} p_l^{G[j,l]} * mono.
    #
    # That is exactly the QB-3 cancellation (reduce the exponent BEFORE
    # exponentiating).  Recompute the gas factor at FLOORED p, then divide by
    # the same floored p -- identical in form to r_eps / th_eps for the surface.
    #
    # It matters at every PFR inlet, where every gas PRODUCT is exactly zero,
    # and it is invisible forward: r_j genuinely is 0 there, so the trajectory
    # is correct while dtheta/dp = -(g_theta)^-1 g_p silently loses the term.
    # Measured on ethylene before the fix: 4 entries reading 0.0 against
    # _analytical_dr_dx's 2.69e+06 / 1.24e+07 / 3.07e+06 / 4.30e+07.
    p_eps = jnp.maximum(p_gas, eps)
    r_eps_gas = k * _gasfactor(struct, p_eps) * mono                 # (n_rxn,)
    dr_dgas = (r_eps_gas[:, None] * G) / p_eps[None, :]              # (n_rxn, nobs)

    n_sp = x_full.shape[0]
    n_rxn = r.shape[0]
    dr_dx = jnp.zeros((n_sp, n_rxn), dtype=jnp.float64)
    dr_dx = dr_dx.at[:nobs, :].set(dr_dgas.T)
    dr_dx = dr_dx.at[nobs:, :].set(dr_dsurf.T)
    return dr_dx, r


def qb_rate(mkm, struct, mparams_shifted, x_full, theta):
    """Rate-ONLY H-tensor eval: r = k * gasfactor(p) * mono(x_full[nobs:]).

    Cheaper than :func:`qb_dr_dx` (no Jacobian); used in the chord
    Newton's per-iteration residual.  Fully JIT-compatible.
    """
    nobs = int(mkm.nobs)
    k = mkm.k(mparams_shifted, [x_full, theta])
    gasfac = _gasfactor(struct, x_full[:nobs])
    mono = _logspace_mono(struct['Asurf'], x_full[nobs:])   # order-agnostic (fast)
    return k * gasfac * mono


def _logspace_mono(Asurf, theta):
    """Order-agnostic surface monomial via log-space: exp(A_surf @ log theta).

    O(n_rxn * n_surf) at ANY reaction order -- no dense order-d E-tensor
    einsum (which was the order-7 slowdown).
    """
    return jnp.exp(jnp.dot(Asurf, jnp.log(jnp.maximum(theta, 1e-300)),
                           precision=Precision.HIGHEST))


def qb_fold_o2(mkm, struct, mparams_shifted, p_gas):
    """Gas-fold the H-tensor into order-2-in-theta surface blocks (C, B1, B2).

    g(theta) = M_surf @ (coef * mono) collapses, at fixed gas p, to
        g_i(theta) = C_i(p) + sum_l B1_il(p) theta_l + sum_lm B2_ilm theta_l theta_m
    with
        coef_j = k_j * gasfactor_j(p),
        C_i  = sum_j M_surf[i,j] coef_j order0_j          (theta^0)
        B1_il = sum_j M_surf[i,j] coef_j E1s[j,l]          (theta^1)
        B2_ilm = sum_j M_surf[i,j] coef_j E2s[j,l,m]       (theta^2)
    Valid when the SURFACE order is <= 2 (gas folded into coef); this is the
    order-2 K FORMULATION.  Requires struct['E3s'] surface block to be zero
    (i.e. no surface-order-3 terms) -- true for CO2.  Fully JIT-compatible.
    """
    import numpy as np
    if mkm.interaction is not None:
        raise ValueError("qb_fold_o2 requires coverage-independent rate constants; "
                         "use qb_rate/qb_dr_dx for interactions")
    surface_orders = np.maximum(-np.asarray(mkm.M)[mkm.nobs:], 0).sum(axis=0)
    if np.any(surface_orders > 2):
        raise ValueError("qb_fold_o2 requires surface reaction orders <= 2; "
                         "use the general qb_rate/qb_dr_dx backend")
    P = Precision.HIGHEST
    Msurf = struct['Msurf']                                       # (n_surf, n_rxn)
    k = mkm.k(mparams_shifted, [jnp.concatenate((p_gas, jnp.zeros(struct['n_surf']))),
                               jnp.zeros(struct['n_surf'])])
    coef = k * _gasfactor(struct, p_gas)                          # (n_rxn,)
    Mc = Msurf * coef[None, :]                                    # (n_surf, n_rxn)
    C = jnp.dot(Mc, struct['order0'], precision=P)                # (n_surf,)
    B1 = jnp.dot(Mc, struct['E1s'], precision=P)                  # (n_surf, n_surf)
    B2 = jnp.einsum('ij,jlm->ilm', Mc, struct['E2s'], precision=P)  # (n_surf, n_surf, n_surf)
    return C, B1, B2


def qb_eigenproj_solve(mkm, struct, mparams_shifted, p_gas,
                      n_iter=80, n_slow=None, damping=0.5, theta_init=None):
    """CSP-eigenprojection solve of the order-2 K FORMULATION (the qcspax leg).

    This is the "eigenprojection ON" toggle of the K-formulation backend.  It
    gas-folds the H-tensor (qb_fold_o2) into (C, B1, B2), absorbs the
    constant C into the linear block via the simplex closure Sum theta = 1
    (C_i = C_i * Sum_l theta_l => B1' = B1 + C (outer) 1), and then calls the
    EXISTING ``qcspax.qcspax_solve`` on the normalized blocks.

    Routing through qcspax_solve is deliberate: it demonstrates that qcspax is
    a strict SUBSET of the K formulation -- namely order-2 + simplex-closure +
    CSP-eigenprojection -- and simultaneously fixes qcspax's stock builder,
    which counts TOTAL reactant order and rejects CO2's order-3 adsorptions;
    the gas-fold here makes the formulation genuinely order-2-in-theta.
    Fully JIT-compatible.

    Returns (theta, resid_history).
    """
    from circx.mkm.qcspax import qcspax_solve
    if mkm.n_pools != 1:
        raise ValueError("qb_eigenproj_solve supports one site pool; "
                         "use the per-pool PSSH Newton solver")
    n_surf = struct['n_surf']
    C, B1, B2 = qb_fold_o2(mkm, struct, mparams_shifted, p_gas)
    # Simplex closure Sum theta = 1 folds the constant C into the linear block:
    #   C_i == C_i * Sum_l theta_l == Sum_l (C_i) theta_l  => add C_i to every col.
    B1p = B1 + C[:, None]
    kappa = jnp.maximum(jnp.max(jnp.abs(B2)),
                        jnp.maximum(jnp.max(jnp.abs(B1p)), 1e-30))
    # qcspax_solve residual/linearization operate on K_n=B2/kappa, B_n=B1'/kappa,
    # which are EXACTLY qcspax's (K_ss_n, B_n) for this formulation.
    theta, resid = qcspax_solve(B2 / kappa, B1p / kappa, int(n_surf),
                                n_iter, n_slow, damping=damping,
                                theta_init=theta_init)
    return theta, resid


def make_qb_dr_dx(mkm):
    """Return ``(struct, dr_dx_fn, rate_fn)`` for the H-tensor PSSH backend.

    - ``dr_dx_fn(mkm, mparams_shifted, x_full, theta) -> (dr_dx, r)`` matches
      the ``_analytical_dr_dx`` contract (full Newton / frozen-Jacobian step).
    - ``rate_fn(mkm, mparams_shifted, x_full, theta) -> r`` is the rate-only
      path for the chord loop's residual.

    Both close over a single parameter-independent ``struct`` (E-tensors built
    once).  All returned callables are JIT-compatible; ``build`` itself uses
    numpy and MUST run at trace time / in Python (not inside a traced body's
    value-dependent branch), which is how circx invokes it.
    """
    struct = build_qb_backend(mkm)

    def dr_dx_fn(mkm_, mparams_shifted, x_full, theta):
        return qb_dr_dx(mkm_, struct, mparams_shifted, x_full, theta)

    def rate_fn(mkm_, mparams_shifted, x_full, theta):
        return qb_rate(mkm_, struct, mparams_shifted, x_full, theta)

    return struct, dr_dx_fn, rate_fn


# ═══════════════════════════════════════════════════════════════════════
# FAST log-space QB backend — the order-agnostic 2.2-2.5x path.
#
# Key ideas (all validated):
#  1. Order-AGNOSTIC monomial via log-space:  mono_j(theta) = exp(A_surf[j,:] . log theta).
#     Cost O(n_rxn * n_surf) at ANY order -- no order-d einsum blowup (the
#     order-7 dense E-tensors were the whole slowdown).
#  2. Pre-baked SVD projection:  Ptil = U_r^T @ M_surf  (n_A x n_rxn), built ONCE.
#     The projected residual U_r^T (M_surf r) = Ptil @ (coef * mono) directly --
#     no separate rate vector, no separate A.r matvec.  (U_r^T M_surf = Sigma_r A,
#     so this IS the circx A/B constraint as a reduced polynomial; single
#     constraint -- B is redundant with A, verified.)
#  3. coef_j(p) = k_j * gasfactor_j(p) precomputed once per gas step; k stays
#     live from mparams so autodiff wrt log-k is preserved.
#  4. Chord Newton: assemble+pinv the (n_A+1)-square augmented Jacobian once,
#     cheap residual-only iterations after -- matches circx's chord core.
#
# Measured: CO2 (order 2) 2.21x, ethylene (order 7) 2.51x vs power-law, same
# trajectory, relres 1e-8 / 1e-16.  Exact analytic derivatives preserved.
# ═══════════════════════════════════════════════════════════════════════

def build_qb_fast(mkm, threshold=1e-9):
    """Build the parameter-independent fast-QB structure (numpy, trace-safe).

    Returns a dict of constant arrays:
        Asurf : (n_rxn, n_surf)  surface reactant-order matrix  (mono exponents)
        Agas  : (n_rxn, nobs)    gas reactant-order matrix       (gasfactor exp)
        Ptil  : (n_A, n_rxn)     pre-baked SVD projection U_r^T @ M_surf
        nobs, n_surf, n_A
    ``k`` is supplied live from log-k at solve time. This helper requires
    coverage-independent rates and its solver closes exactly one site pool.
    """
    import numpy as _np
    if mkm.interaction is not None:
        raise ValueError("build_qb_fast requires coverage-independent rate constants; "
                         "use make_qb_dr_dx with the per-pool PSSH Newton solver")
    if mkm.n_pools != 1:
        raise ValueError("build_qb_fast supports one site pool; "
                         "use make_qb_dr_dx with the per-pool PSSH Newton solver")
    M = _np.asarray(mkm.M, dtype=_np.float64)
    nobs = int(mkm.nobs); n_surf = M.shape[0] - nobs
    Msurf = M[nobs:, :]
    Asurf = _np.maximum(-Msurf, 0.0).T                  # (n_rxn, n_surf)
    Agas = _np.maximum(-M[:nobs, :], 0.0).T             # (n_rxn, nobs)
    U, S, _ = _np.linalg.svd(Msurf, full_matrices=False)
    Ur = U[:, S > threshold]                            # (n_surf, n_A)
    Ptil = Ur.T @ Msurf                                 # (n_A, n_rxn)
    return dict(Asurf=jnp.asarray(Asurf), Agas=jnp.asarray(Agas),
                Ptil=jnp.asarray(Ptil), nobs=nobs, n_surf=int(n_surf),
                n_A=int(Ur.shape[1]))


def _qb_fast_coef(fast, mparams_shifted, p_gas):
    """coef_j = k_j * gasfactor_j(p), gas folded, k live from mparams."""
    P = Precision.HIGHEST
    k = jnp.exp(mparams_shifted[0])
    Agas = fast['Agas']
    logp = jnp.where(p_gas > 0.0, jnp.log(jnp.maximum(p_gas, 1e-300)), 0.0)
    gf = jnp.exp(jnp.dot(Agas, logp, precision=P))
    zero = jnp.any((Agas > 0.0) & (p_gas[None, :] <= 0.0), axis=1)
    return k * jnp.where(zero, 0.0, gf)


def _qb_fast_mono(fast, theta):
    """Order-agnostic monomial: mono_j = exp(A_surf[j,:] . log theta)."""
    return jnp.exp(jnp.dot(fast['Asurf'],
                           jnp.log(jnp.maximum(theta, 1e-300)),
                           precision=Precision.HIGHEST))


def qb_fast_residual(fast, coef, theta):
    """Projected reduced PSSH residual  R = U_r^T (M_surf r) = Ptil @ (coef*mono)."""
    return jnp.dot(fast['Ptil'], coef * _qb_fast_mono(fast, theta),
                   precision=Precision.HIGHEST)


def qb_fast_jacobian(fast, coef, theta):
    """Exact analytic reduced Jacobian dR/dtheta via the power rule (any order)."""
    P = Precision.HIGHEST
    m = _qb_fast_mono(fast, theta)
    th_safe = jnp.maximum(theta, 1e-300)
    dm = (m[:, None] * fast['Asurf']) / th_safe[None, :]   # (n_rxn, n_surf)
    return jnp.dot(fast['Ptil'], coef[:, None] * dm, precision=P)  # (n_A, n_surf)


def qb_fast_solve(fast, mparams_shifted, p_gas, theta0, n_iter,
                  damping=0.5, rcond=1e-12):
    """Full Newton on the pre-projected reduced polynomial + site-balance closure.

    Re-assembles the exact analytic Jacobian each iteration (the fast log-space
    Jacobian is cheap, so full Newton stays fast) with the same sc-row-scaling
    as the production power-law core -- this is robust to the gas state moving
    between integrator steps, where a frozen-Jacobian chord diverges.  Static
    ``n_iter`` scan.  Returns the converged surface coverages ``theta``.
    """
    n_surf = fast['n_surf']
    coef = _qb_fast_coef(fast, mparams_shifted, p_gas)
    ones = jnp.ones(n_surf)

    def clip(t):
        t = jnp.maximum(t, 1e-20)
        return t / jnp.sum(t)

    def body(t, _):
        R = qb_fast_residual(fast, coef, t)
        J = qb_fast_jacobian(fast, coef, t)                 # (n_A, n_surf), exact
        g = jnp.concatenate([R, jnp.array([jnp.sum(t) - 1.0])])
        Jaug = jnp.vstack([J, ones])
        sc = jnp.max(jnp.abs(J)) + 1.0                      # row-scale (cond-robust)
        d = jnp.linalg.lstsq(Jaug / sc, -g / sc, rcond=rcond)[0]
        a = jnp.minimum(1.0, damping / (jnp.max(jnp.abs(d)) + 1e-30))
        return clip(t + a * d), 0.0

    t, _ = lax.scan(body, theta0, None, length=n_iter)
    return t
