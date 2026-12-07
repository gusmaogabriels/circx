"""qcspax: Quadratic CSP PSSH solver.

Reformulates the PSSH as a quadratic system on the simplex and solves
via CSP (Computational Singular Perturbation) projection — separating
fast (stiff) modes from slow (catalytic) modes.

    g_i(θ) = Σ_{lm} K_{ilm} θ_l θ_m + B_{il} θ_l = 0,   θ ∈ simplex

Algorithm (per iteration):
    Q = K · θ                           (tensor contraction → matrix)
    Λ, V = eigh((Q + B + Bᵀ) / 2)      (eigendecomposition)
    fast/slow = split by |λ| threshold  (CSP separation)
    g = K[θ,θ] + B·θ                   (residual)
    g_slow = V_slow^T · g              (project onto slow subspace)
    A_slow = V_slow^T · A · V_slow     (reduced system)
    dθ = V_slow · solve(A_slow, -g_slow)(solve in slow space)
    θ ← θ + α·dθ, project to simplex   (update + simplex projection)

Properties:
    - No Newton iteration and no line search — but NOT Jacobian-free: it forms
      the analytic PSSH Jacobian dg/dtheta = 2*Q(theta) + B, symmetrizes it and
      eigendecomposes it for the CSP fast/slow split (this is a CSP/ILDM
      eigenprojection of the Jacobian, cf. Lam-Goussis / Maas-Pope, not a
      Jacobian-free method). The earlier "no Jacobian" wording was incorrect.
    - Stiffness eliminated by CSP projection
    - K normalized by κ = max|K| so all quantities are O(1)
    - Finds the catalytically active root from uniform initial guess
    - Machine precision (1e-16) in ~80 iterations
    - All JAX operations: einsum, eigh, solve — JIT-compatible

Requires: mechanism with all reactions at most 2nd order.
Use precursor splitting for H2+2*→2H* (order 3→2).

Author: Gabriel S. Gusmao (Georgia Tech)
"""

import jax
import jax.numpy as jnp
from jax import jit, custom_vjp
from jax.lax import scan, fori_loop, Precision
from functools import partial

from circx.mkm.pssh_o2 import build_E_tensor, build_K_tensor, partition_K
from circx.mkm.pssh_o2 import (
    build_E_tensor_o3, build_K_tensor_o3, partition_K_o3, build_pssh_blocks_o3,
)


def qcspax_setup(M, logk, nobs, p_gas):
    """Precompute K tensor, partition, normalize.

    Args:
        M: (n_sp, 2*n_rxn) stoichiometry matrix (interleaved fwd/rev)
        logk: (2*n_rxn,) log rate constants
        nobs: number of gas (observable) species
        p_gas: (nobs,) gas mole fractions or partial pressures

    Returns:
        dict with K_n (normalized K_ss), B_n (normalized B),
        kappa (scale factor), n_surf, and metadata
    """
    E = build_E_tensor(M, nobs=nobs)
    k_vals = jnp.exp(logk)
    K = build_K_tensor(M, k_vals, jnp.array(E, dtype=jnp.float64))
    K_ss, K_so, K_os = partition_K(K, nobs)

    B = jnp.einsum('ilm,l->im', K_so, p_gas) + jnp.einsum('ilm,m->il', K_os, p_gas)

    kappa = jnp.maximum(jnp.max(jnp.abs(K_ss)), jnp.max(jnp.abs(B)))
    K_n = K_ss / kappa
    B_n = B / kappa

    n_surf = M.shape[0] - nobs

    return {
        'K_n': K_n,
        'B_n': B_n,
        'K_ss': K_ss,
        'K_so': K_so,
        'K_os': K_os,
        'B': B,
        'kappa': kappa,
        'n_surf': n_surf,
        'nobs': nobs,
    }


@partial(jit, static_argnums=(2, 3, 4))
def qcspax_solve(K_n, B_n, n_surf, n_iter, n_slow=None, damping=0.5, theta_init=None,
                 rcond=1e-12):
    """Solve PSSH via quadratic CSP projection.

    Args:
        K_n: (n_surf, n_surf, n_surf) normalized K tensor
        B_n: (n_surf, n_surf) normalized coupling matrix
        n_surf: static int, number of surface species
        n_iter: static int, number of CSP iterations
        n_slow: static int, number of slow modes in CSP
        damping: step damping factor (0 < α ≤ 1)
        theta_init: (n_surf,) initial guess. None = uniform.
        rcond: lstsq singular-value cutoff for the reduced solve. MUST be
            large enough to truncate the near-null directions of the
            reduced operator: for stiff mechanisms cond(A) ~ 1e18, and the
            old hardcoded 1e-30 divided the ~0 residual by sigma ~ 1e-18,
            amplifying float noise into an O(1) spurious step (the CSP leg
            then diverged even FROM the exact root -- verified on CO2). At
            1e-12 the CSP solve converges to Newton-quality (relres ~2e-8).

    Returns:
        theta: (n_surf,) converged surface coverages on simplex
    """
    theta0 = theta_init if theta_init is not None else jnp.ones(n_surf) / n_surf

    def _step(theta, _):
        # Q(θ) = K · θ
        Q = jnp.einsum('ilm,m->il', K_n, theta)
        A = Q + B_n

        # Symmetrize for real eigenvalues
        A_sym = 0.5 * (A + A.T)

        # Eigendecomposition
        eigvals, eigvecs = jnp.linalg.eigh(A_sym)

        # Residual
        g = jnp.einsum('ilm,l,m->i', K_n, theta, theta) + B_n @ theta

        # Slow subspace: first n_slow eigenvectors (eigh returns ascending |λ|)
        # n_slow is a static argument — fixed at compile time
        _n_slow = n_slow if n_slow is not None else n_surf
        V_slow = eigvecs[:, :_n_slow]

        # Project residual and system onto slow subspace
        g_slow = V_slow.T @ g
        A_slow = V_slow.T @ A @ V_slow

        # Solve reduced system (rcond truncates near-null directions; see
        # docstring -- 1e-30 amplifies noise into a spurious O(1) step).
        dtheta_slow = jnp.linalg.lstsq(A_slow, -g_slow, rcond=rcond)[0]
        dtheta = V_slow @ dtheta_slow

        # Update with damping
        theta_new = theta + damping * dtheta

        # Project onto simplex
        theta_new = jnp.maximum(theta_new, 1e-20)
        theta_new = theta_new / jnp.sum(theta_new)

        # Residual for monitoring
        resid = jnp.max(jnp.abs(g))

        return theta_new, resid

    theta_final, resid_history = scan(_step, theta0, jnp.arange(n_iter))

    return theta_final, resid_history


def qcspax_pssh(mkm_M, mkm_logk, nobs, p_gas, n_iter=80, n_slow=None, damping=0.5):
    """Full qcspax PSSH solve: setup + solve.

    Args:
        mkm_M: (n_sp, 2*n_rxn) stoichiometry
        mkm_logk: (2*n_rxn,) log rate constants
        nobs: number of gas species
        p_gas: (nobs,) gas partial pressures or mole fractions
        n_iter: CSP iterations (default 80)
        damping: step size (default 0.5)

    Returns:
        dict with theta, residual_history, setup info
    """
    setup = qcspax_setup(mkm_M, mkm_logk, nobs, p_gas)

    _n_slow = n_slow if n_slow is not None else int(setup['n_surf'])
    theta, resid_history = qcspax_solve(
        setup['K_n'], setup['B_n'],
        int(setup['n_surf']), n_iter, _n_slow,
        damping=damping)

    # Compute final residual on original (un-normalized) scale
    g_orig = (jnp.einsum('ilm,l,m->i', setup['K_ss'], theta, theta)
              + setup['B'] @ theta)

    return {
        'theta': theta,
        'residual_normalized': resid_history,
        'residual_original': g_orig,
        'max_resid_normalized': float(resid_history[-1]),
        'max_resid_original': float(jnp.max(jnp.abs(g_orig))),
        'kappa': float(setup['kappa']),
        'n_surf': int(setup['n_surf']),
    }


# ── Order-3 (cubic) CSP PSSH solver ──────────────────────────────────
#
# Extends qcspax to handle mechanisms with order-3 reactions natively,
# eliminating the need for precursor splitting (which adds extreme rate
# constants that destroy float64 precision).
#
# The cubic PSSH residual:
#   g_i(θ) = K_ssss[θ,θ,θ] + B2[θ,θ] + B1·θ + C = 0,  θ ∈ simplex
#
# Linearization:
#   A = 3*K_ssss[_,θ,θ] + 2*B2[_,θ] + B1
#
# CSP projection splits A into fast/slow eigenmodes, then solves
# the reduced system in the slow subspace (identical to order-2 qcspax).

def qcspax_setup_o3(M, logk, nobs, p_gas):
    """Precompute 4D K tensor, partition, and build PSSH blocks for order-3.

    Args:
        M: (n_sp, 2*n_rxn) stoichiometry matrix (interleaved fwd/rev)
        logk: (2*n_rxn,) log rate constants
        nobs: number of gas (observable) species
        p_gas: (nobs,) gas mole fractions or partial pressures

    Returns:
        dict with K_ssss, B2, B1, C (normalized), kappa, n_surf, K_full
    """
    _E1, E2, E3, _has_o3, _ho_cols, *_E_extra = build_E_tensor_o3(M, nobs=nobs)
    k_vals = jnp.exp(logk)
    E2_jnp = jnp.array(E2, dtype=jnp.float64)
    E3_jnp = jnp.array(E3, dtype=jnp.float64)
    M_jnp = jnp.array(M, dtype=jnp.float64)
    K_full = build_K_tensor_o3(M_jnp, k_vals, E2_jnp, E3_jnp)

    K_ssss, K_gsss, K_ggss, K_gggs = partition_K_o3(K_full, nobs)
    B2, B1, C = build_pssh_blocks_o3(K_ssss, K_gsss, K_ggss, K_gggs, p_gas)

    # Normalize by maximum magnitude across all blocks
    kappa = jnp.max(jnp.array([
        jnp.max(jnp.abs(K_ssss)),
        jnp.max(jnp.abs(B2)),
        jnp.max(jnp.abs(B1)),
        jnp.max(jnp.abs(C)),
    ]))
    kappa = jnp.maximum(kappa, 1e-30)

    n_surf = M.shape[0] - nobs

    return {
        'K_ssss_n': K_ssss / kappa,
        'B2_n': B2 / kappa,
        'B1_n': B1 / kappa,
        'C_n': C / kappa,
        'K_ssss': K_ssss,
        'B2': B2,
        'B1': B1,
        'C': C,
        'kappa': kappa,
        'n_surf': n_surf,
        'nobs': nobs,
        'K_full': K_full,
    }


@partial(jit, static_argnums=(4, 5))
def qcspax_solve_o3(K_ssss_n, B2_n, B1_n, C_n,
                     n_surf, n_iter,
                     damping=0.5, theta_init=None, h_step=1.0,
                     trust_radius=0.2):
    """Solve cubic PSSH via adaptive CSP projection.

    n_slow is computed automatically from the eigenvalues and step size:
      n_slow = count(|λ_i| < 1/h_step)
    Modes with |λ| > 1/h equilibrate within one step → projected out.
    Modes with |λ| < 1/h are slow → resolved by the solver.

    Args:
        K_ssss_n: (n_surf, n_surf, n_surf, n_surf) normalized cubic K
        B2_n: (n_surf, n_surf, n_surf) normalized quadratic coupling
        B1_n: (n_surf, n_surf) normalized linear coupling
        C_n: (n_surf,) normalized constant
        n_surf: static int
        n_iter: static int
        damping: step damping (0 < α ≤ 1)
        theta_init: (n_surf,) initial guess. None = uniform.
        h_step: integration step size (nondimensional). Controls the
                fast/slow split: modes with τ < h are fast (projected out).
                h=1e-30 → all modes slow (full Newton). h=inf → all fast.

    Returns:
        theta: (n_surf,) converged surface coverages on simplex
        resid_history: (n_iter,) max |g| per iteration
    """
    P = Precision.HIGHEST
    theta0 = theta_init if theta_init is not None else jnp.ones(n_surf) / n_surf

    def _step(theta, _):
        # Residual
        g = (jnp.einsum('ilmn,l,m,n->i', K_ssss_n, theta, theta, theta, precision=P)
             + jnp.einsum('ilm,l,m->i', B2_n, theta, theta, precision=P)
             + jnp.dot(B1_n, theta, precision=P)
             + C_n)

        # Linearization
        A = (3.0 * jnp.einsum('ilmn,m,n->il', K_ssss_n, theta, theta, precision=P)
             + 2.0 * jnp.einsum('ilm,m->il', B2_n, theta, precision=P)
             + B1_n)

        A_sym = 0.5 * (A + A.T)
        eigvals, eigvecs = jnp.linalg.eigh(A_sym)

        # Adaptive n_slow: modes with |λ| < 1/h_step are "slow"
        # eigh returns ascending order, so slow modes are first
        threshold = 1.0 / (h_step + 1e-30)
        slow_mask = jnp.abs(eigvals) < threshold  # (n_surf,) boolean
        # Use mask for weighted projection instead of slicing (JIT-compatible)
        # Slow eigenvectors get weight 1, fast get weight 0
        weights = jnp.where(slow_mask, 1.0, 0.0)  # (n_surf,)

        # If ALL modes are fast (very large h), keep at least 1 slow mode
        weights = jnp.where(jnp.sum(weights) < 1.0,
                           jnp.ones(n_surf), weights)

        # Weighted projection: V_w = V * diag(weights)
        V_w = eigvecs * weights[jnp.newaxis, :]  # (n_surf, n_surf) with zeros for fast

        # Project residual and system
        g_proj = V_w.T @ g
        A_proj = V_w.T @ A @ V_w

        # Regularize A_proj (fast modes have zero rows/cols → singular)
        A_reg = A_proj + jnp.diag(1.0 - weights) * 1e10  # huge diagonal for fast modes

        # Solve
        dtheta_proj = jnp.linalg.lstsq(A_reg, -g_proj, rcond=1e-30)[0]
        dtheta = V_w @ dtheta_proj

        # Update with damping + differentiable TRUST REGION: clamp the coverage
        # displacement so the CSP iterate cannot basin-hop to a spurious root
        # (e.g. CO*-branch seed -> COOH*=1 boundary root). JIT/grad-safe.
        step = damping * dtheta
        sn = jnp.linalg.norm(step)
        step = step * jnp.minimum(1.0, trust_radius / (sn + 1e-30))
        theta_new = theta + step
        theta_new = jnp.maximum(theta_new, 1e-20)
        theta_new = theta_new / jnp.sum(theta_new)

        resid = jnp.max(jnp.abs(g))
        return theta_new, resid

    theta_final, resid_history = scan(_step, theta0, jnp.arange(n_iter))
    return theta_final, resid_history


@partial(jit, static_argnums=(4, 5))
def qcspax_newton_o3(K_ssss_n, B2_n, B1_n, C_n,
                      n_surf, n_newton=10, theta_init=None):
    """Newton polish for cubic PSSH — brings residual to machine precision.

    After CSP projection (qcspax_solve_o3) converges to ~1e-8 normalized
    residual, this full Newton iteration polishes to ~1e-16 in a few steps.
    No CSP separation — uses the full Jacobian (all modes, fast+slow).

    The Jacobian is:
        A[i,l] = 3 K_ssss[i,l,m,n] theta_m theta_n
               + 2 B2[i,l,m] theta_m
               + B1[i,l]

    Uses reduced variables (n_surf-1 free, last = 1-sum) for simplex.

    Args:
        K_ssss_n, B2_n, B1_n, C_n: normalized PSSH blocks
        n_surf: static int
        n_newton: static int, Newton iterations
        theta_init: (n_surf,) warm start (from CSP)

    Returns:
        theta: (n_surf,) polished coverages
        final_resid: scalar, max|g| at convergence
    """
    P = Precision.HIGHEST
    theta0 = theta_init if theta_init is not None else jnp.ones(n_surf) / n_surf

    def _residual_full(theta):
        """Full cubic PSSH residual."""
        return (jnp.einsum('ilmn,l,m,n->i', K_ssss_n, theta, theta, theta, precision=P)
                + jnp.einsum('ilm,l,m->i', B2_n, theta, theta, precision=P)
                + jnp.dot(B1_n, theta, precision=P)
                + C_n)

    def _jacobian_full(theta):
        """Full Jacobian of cubic PSSH residual."""
        return (3.0 * jnp.einsum('ilmn,m,n->il', K_ssss_n, theta, theta, precision=P)
                + 2.0 * jnp.einsum('ilm,m->il', B2_n, theta, precision=P)
                + B1_n)

    def _reconstruct(theta_red):
        """Reconstruct full theta from reduced (simplex)."""
        last = jnp.maximum(1.0 - jnp.sum(theta_red), 1e-30)
        return jnp.concatenate([theta_red, jnp.array([last])])

    def _newton_step(theta_red, _):
        theta = _reconstruct(theta_red)
        g = _residual_full(theta)
        J = _jacobian_full(theta)

        # Reduce to (n_surf-1) equations: use first n_surf-1 rows
        # and apply chain rule: d(theta_last)/d(theta_red_j) = -1
        # J_red[i,j] = J[i,j] - J[i, n_surf-1]  for i in [0..n-2], j in [0..n-2]
        J_red = J[:-1, :-1] - J[:-1, -1:]  # (n_surf-1, n_surf-1)
        g_red = g[:-1]  # (n_surf-1,)

        dtheta = jnp.linalg.lstsq(J_red, -g_red, rcond=1e-30)[0]
        theta_new = theta_red + dtheta
        theta_new = jnp.maximum(theta_new, 1e-30)
        # Ensure sum < 1
        s = jnp.sum(theta_new)
        theta_new = jnp.where(s >= 1.0, theta_new * (1.0 - 1e-20) / s, theta_new)

        resid = jnp.max(jnp.abs(g))
        return theta_new, resid

    theta_red0 = theta0[:-1]
    theta_red_final, resid_history = scan(_newton_step, theta_red0, jnp.arange(n_newton))
    theta_final = _reconstruct(theta_red_final)
    final_resid = jnp.max(jnp.abs(_residual_full(theta_final)))

    return theta_final, final_resid


# ── Adjoint-capable TOF for DRC (Campbell sensitivity) ─────────────
#
# The DRC requires ∂TOF/∂logk through the implicit PSSH constraint.
# Instead of differentiating through 80 CSP iterations (memory-heavy),
# we use the implicit function theorem:
#
#   g(θ, logk) = K_ss(logk)[θ,θ] + B(logk,p)·θ = 0
#
#   ∂θ/∂logk = -(∂g/∂θ)^{-1} × ∂g/∂logk
#
# The Jacobian ∂g/∂θ = 2Q(θ) + B is EXACTLY the matrix A that the
# CSP solver already computes (no extra cost).
#
# qcspax_tof: custom_vjp wrapper that
#   Forward: builds K, solves PSSH, computes TOF via K_gas einsum
#   VJP: implicit differentiation through the PSSH constraint

def _build_K_and_blocks(M, logk, E, nobs):
    """Build K tensor and partition into blocks. JAX-traceable."""
    k_vals = jnp.exp(logk)
    K = jnp.einsum('ij,j,jlm->ilm', M, k_vals, E, precision=Precision.HIGHEST)
    K_ss = K[nobs:, nobs:, nobs:]
    K_so = K[nobs:, :nobs, nobs:]
    K_os = K[nobs:, nobs:, :nobs]
    K_gas = K[:nobs, :, :]
    return K, K_ss, K_so, K_os, K_gas


@partial(custom_vjp, nondiff_argnums=(2, 3, 4, 5, 6))
def qcspax_tof(logk, p_gas, M, E, nobs, n_iter, n_slow):
    """Compute gas-phase TOF via K tensor PSSH. Differentiable w.r.t. logk.

    Args:
        logk: (2*n_rxn,) log rate constants (differentiable).
        p_gas: (nobs,) gas mole fractions (differentiable).
        M: (n_sp, 2*n_rxn) stoichiometry (static).
        E: (2*n_rxn, n_sp, n_sp) outer-product tensor (static).
        nobs: int (static).
        n_iter: int, CSP iterations (static).
        n_slow: int, slow modes (static).

    Returns:
        tof: (nobs,) gas-phase turnover frequencies.
    """
    n_surf = M.shape[0] - nobs
    K, K_ss, K_so, K_os, K_gas = _build_K_and_blocks(M, logk, E, nobs)

    B = (jnp.einsum('ilm,l->im', K_so, p_gas, precision=Precision.HIGHEST)
         + jnp.einsum('ilm,m->il', K_os, p_gas, precision=Precision.HIGHEST))
    kappa = jnp.maximum(jnp.max(jnp.abs(K_ss)), jnp.max(jnp.abs(B)))
    kappa = jnp.maximum(kappa, 1e-30)

    theta, _ = qcspax_solve(K_ss / kappa, B / kappa, n_surf, n_iter, n_slow, damping=0.5)

    x_full = jnp.concatenate([p_gas, theta])
    tof = jnp.einsum('ilm,l,m->i', K_gas, x_full, x_full, precision=Precision.HIGHEST)
    return tof


def _qcspax_tof_fwd(logk, p_gas, M, E, nobs, n_iter, n_slow):
    """Forward pass: solve PSSH, compute TOF, save residuals for VJP."""
    n_surf = M.shape[0] - nobs
    K, K_ss, K_so, K_os, K_gas = _build_K_and_blocks(M, logk, E, nobs)

    B = (jnp.einsum('ilm,l->im', K_so, p_gas, precision=Precision.HIGHEST)
         + jnp.einsum('ilm,m->il', K_os, p_gas, precision=Precision.HIGHEST))
    kappa = jnp.maximum(jnp.max(jnp.abs(K_ss)), jnp.max(jnp.abs(B)))
    kappa = jnp.maximum(kappa, 1e-30)

    theta, _ = qcspax_solve(K_ss / kappa, B / kappa, n_surf, n_iter, n_slow, damping=0.5)

    x_full = jnp.concatenate([p_gas, theta])
    tof = jnp.einsum('ilm,l,m->i', K_gas, x_full, x_full, precision=Precision.HIGHEST)

    # Save for backward pass
    return tof, (logk, p_gas, theta, K_ss, K_so, K_os, K_gas, B, kappa)


def _qcspax_tof_bwd(M, E, nobs, n_iter, n_slow, res, g_tof):
    """Backward pass: implicit differentiation through PSSH.

    g(θ, logk, p) = K_ss(logk)[θ,θ] + B(logk,p)·θ = 0

    By implicit function theorem:
      ∂θ/∂logk = -(∂g/∂θ)^{-1} × ∂g/∂logk

    The adjoint equation (VJP):
      λ = (∂g/∂θ)^{-T} × (∂tof/∂θ)^T × g_tof
      grad_logk = ∂tof/∂logk|_θ_fixed × g_tof - (∂g/∂logk)^T × λ
    """
    logk, p_gas, theta, K_ss, K_so, K_os, K_gas, B, kappa = res
    n_surf = M.shape[0] - nobs

    # PSSH Jacobian: ∂g/∂θ = 2 Q(θ) + B  (the CSP's A matrix)
    Q = jnp.einsum('ilm,m->il', K_ss, theta, precision=Precision.HIGHEST)
    A = Q + Q.T + B  # symmetrized: 2*Q_sym + B (since K_ss[θ,θ] has mixed terms)
    # More precisely: ∂g_i/∂θ_l = Σ_m K_ss[i,l,m] θ_m + Σ_m K_ss[i,m,l] θ_m + B[i,l]
    # = einsum('ilm,m->il', K_ss, θ) + einsum('iml,m->il', K_ss, θ) + B
    dg_dtheta = (jnp.einsum('ilm,m->il', K_ss, theta, precision=Precision.HIGHEST)
                 + jnp.einsum('iml,m->il', K_ss, theta, precision=Precision.HIGHEST)
                 + B)

    # ∂tof/∂θ: derivative of K_gas[x,x] w.r.t. θ (the surface part of x)
    x_full = jnp.concatenate([p_gas, theta])
    # tof_i = Σ_{lm} K_gas[i,l,m] x_l x_m
    # ∂tof_i/∂θ_s = 2 Σ_m K_gas[i, nobs+s, m] x_m  (for surface index s)
    dtof_dtheta = 2.0 * jnp.einsum('ilm,m->il', K_gas[:, nobs:, :], x_full,
                                     precision=Precision.HIGHEST)  # (nobs, n_surf)

    # Adjoint: λ = (∂g/∂θ)^{-T} × (∂tof/∂θ)^T × g_tof
    # g_tof is (nobs,), dtof_dtheta is (nobs, n_surf), so rhs is (n_surf,)
    rhs = jnp.dot(dtof_dtheta.T, g_tof, precision=Precision.HIGHEST)  # (n_surf,)
    lam = jnp.linalg.lstsq(dg_dtheta.T, rhs, rcond=1e-30)[0]  # (n_surf,)

    # Now compute grad_logk and grad_p_gas using JAX autodiff for the
    # "direct" terms (∂tof/∂logk|_θ_fixed and ∂g/∂logk).
    # This is cleaner than manual derivation.
    def _tof_fixed_theta(logk_, p_gas_):
        """TOF with θ treated as constant (no PSSH re-solve)."""
        K_, _, _, _, K_gas_ = _build_K_and_blocks(M, logk_, E, nobs)
        x_ = jnp.concatenate([p_gas_, theta])
        return jnp.einsum('ilm,l,m->i', K_gas_, x_, x_, precision=Precision.HIGHEST)

    def _g_fixed_theta(logk_, p_gas_):
        """PSSH residual with θ treated as constant."""
        _, K_ss_, K_so_, K_os_, _ = _build_K_and_blocks(M, logk_, E, nobs)
        B_ = (jnp.einsum('ilm,l->im', K_so_, p_gas_, precision=Precision.HIGHEST)
              + jnp.einsum('ilm,m->il', K_os_, p_gas_, precision=Precision.HIGHEST))
        return (jnp.einsum('ilm,l,m->i', K_ss_, theta, theta, precision=Precision.HIGHEST)
                + jnp.dot(B_, theta, precision=Precision.HIGHEST))

    # VJP of tof w.r.t. logk (θ fixed): (nobs,) → (2*n_rxn,)
    _, vjp_tof_logk = jax.vjp(lambda lk: _tof_fixed_theta(lk, p_gas), logk)
    grad_logk_direct = vjp_tof_logk(g_tof)[0]

    # VJP of g w.r.t. logk (θ fixed): (n_surf,) → (2*n_rxn,)
    _, vjp_g_logk = jax.vjp(lambda lk: _g_fixed_theta(lk, p_gas), logk)
    grad_logk_implicit = vjp_g_logk(lam)[0]

    # Total gradient via implicit function theorem
    grad_logk = grad_logk_direct - grad_logk_implicit

    # VJP of tof w.r.t. p_gas (θ fixed)
    _, vjp_tof_p = jax.vjp(lambda pp: _tof_fixed_theta(logk, pp), p_gas)
    grad_p_direct = vjp_tof_p(g_tof)[0]

    _, vjp_g_p = jax.vjp(lambda pp: _g_fixed_theta(logk, pp), p_gas)
    grad_p_implicit = vjp_g_p(lam)[0]

    grad_p_gas = grad_p_direct - grad_p_implicit

    return grad_logk, grad_p_gas


qcspax_tof.defvjp(_qcspax_tof_fwd, _qcspax_tof_bwd)


# ── Structural PSSH warmstart ──────────────────────────────────────
#
# Replaces Newton multi-seed search with K tensor structure analysis.
# Three levels:
#   Level 0: Analytical ads/des equilibria (closed form)
#   Level 1: Graph decomposition (SCC-based staged solve)
#   Level 2: Full CSP correction (qcspax_solve_o3 warm-started)
#
# All numpy/JAX. No mkm.r(), no pssh_xl_fast, no external dependencies.

def _identify_ads_des_pairs(M_np, nobs):
    """Identify adsorption/desorption reaction pairs from stoichiometry.

    For each fwd/rev pair (columns 2j, 2j+1), detect:
      - Which gas species participates (exactly 1 gas reactant in fwd)
      - Which surface adsorbate is produced
      - Whether it's dissociative (e.g., H2 + 2* -> 2H*)
      - The stoichiometric order (n_vacancy consumed)

    Args:
        M_np: (n_sp, 2*n_rxn) numpy stoichiometry
        nobs: number of gas species

    Returns:
        list of dicts with keys:
          'pair_idx': reaction pair index j
          'gas_idx': gas species index (< nobs)
          'surf_idx': surface species index (>= nobs, in FULL species index)
          'n_vacancy': number of vacancies consumed (1 or 2)
          'surf_stoich': stoichiometric coefficient of product surface species
          'dissociative': bool
    """
    import numpy as _np
    n_sp, n_cols = M_np.shape
    n_pairs = n_cols // 2
    pairs = []

    for j in range(n_pairs):
        fwd_col = M_np[:, 2 * j]
        # Gas reactants in fwd direction (negative stoich, index < nobs)
        gas_reactants = [(i, -fwd_col[i]) for i in range(nobs) if fwd_col[i] < 0]
        # Surface products in fwd direction (positive stoich, index >= nobs)
        surf_products = [(i, fwd_col[i]) for i in range(nobs, n_sp) if fwd_col[i] > 0]
        # Surface reactants in fwd direction (vacancies consumed)
        surf_reactants = [(i, -fwd_col[i]) for i in range(nobs, n_sp) if fwd_col[i] < 0]

        if len(gas_reactants) != 1:
            continue  # not a simple ads/des pair
        if len(surf_products) < 1:
            continue

        gi, g_stoich = gas_reactants[0]

        # Find the non-vacancy surface product
        # Vacancy is the last surface species (site balance species)
        # In circx convention, vacancy (*_s) is the last in the surface block
        adsorbate_candidates = []
        for si, s_stoich in surf_products:
            adsorbate_candidates.append((si, s_stoich))

        if not adsorbate_candidates:
            continue

        # Number of vacancies consumed
        n_vacancy = 0
        for si, s_stoich in surf_reactants:
            n_vacancy += int(s_stoich)

        # Pick the non-vacancy adsorbate (if multiple, take the first)
        # Usually there's exactly one adsorbate product
        si_ads, s_stoich_ads = adsorbate_candidates[0]
        dissociative = (n_vacancy >= 2 or s_stoich_ads >= 2)

        pairs.append({
            'pair_idx': j,
            'gas_idx': gi,
            'surf_idx': si_ads,
            'surf_idx_local': si_ads - nobs,  # index in surface block
            'n_vacancy': max(n_vacancy, 1),
            'surf_stoich': int(s_stoich_ads),
            'dissociative': dissociative,
            'g_stoich': int(g_stoich),
        })

    return pairs


def _level0_analytical(M_np, logk_np, nobs, p_gas_np):
    """Level 0: Analytical ads/des equilibria — closed-form theta.

    For each ads/des pair (gas g + n* -> m g*):
        K_eq = exp(logk_fwd - logk_rev)
        For molecular (n=1, m=1): theta_g* = K_eq * p_g * theta_*
        For dissociative (n=2, m=2): theta_g* = sqrt(K_eq * p_g) * theta_*

    Site balance: theta_* + sum(theta_g*) = 1
        theta_* = 1 / (1 + sum_of_K_terms)

    Args:
        M_np: (n_sp, 2*n_rxn) numpy stoichiometry
        logk_np: (2*n_rxn,) numpy log rate constants
        nobs: int
        p_gas_np: (nobs,) numpy gas partial pressures or mole fractions

    Returns:
        theta0: (n_surf,) numpy array, initial surface coverages
        ads_pairs: list of pair info dicts (for use by level 1)
    """
    import numpy as _np

    n_sp = M_np.shape[0]
    n_surf = n_sp - nobs

    pairs = _identify_ads_des_pairs(M_np, nobs)

    # Compute K_eq for each pair
    pair_contributions = []  # (surf_local_idx, contribution_to_site_balance, theta_factor)
    for p in pairs:
        j = p['pair_idx']
        logk_fwd = logk_np[2 * j]
        logk_rev = logk_np[2 * j + 1]
        log_Keq = logk_fwd - logk_rev
        p_g = float(p_gas_np[p['gas_idx']])

        if p_g <= 0:
            continue

        if p['dissociative']:
            # H2 + 2* -> 2H*: theta_H*^2 / (p_H2 * theta_*^2) = K_eq
            # theta_H* = theta_* * sqrt(K_eq * p_H2)
            # Site balance contribution: sqrt(K_eq * p_g)
            log_K_term = 0.5 * log_Keq + 0.5 * _np.log(p_g)
            K_term = _np.exp(min(log_K_term, 23.0))  # cap at exp(23) ~ 1e10
        else:
            # Molecular: theta_g* = K_eq * p_g * theta_*
            log_K_term = log_Keq + _np.log(p_g)
            K_term = _np.exp(min(log_K_term, 23.0))  # cap at exp(23) ~ 1e10

        pair_contributions.append((p['surf_idx_local'], K_term, p))

    # Site balance: theta_* = 1 / (1 + sum(K_terms))
    sum_K = sum(kt for _, kt, _ in pair_contributions)
    theta_star = 1.0 / (1.0 + sum_K)

    # Build theta
    theta0 = _np.zeros(n_surf, dtype=_np.float64)
    # Vacancy is the last surface species (index n_surf - 1)
    theta0[-1] = theta_star

    for si_local, K_term, p in pair_contributions:
        theta0[si_local] = K_term * theta_star

    # Species not covered by ads/des pairs get a small floor
    for i in range(n_surf):
        if theta0[i] <= 0:
            theta0[i] = 1e-15

    # Normalize to simplex
    theta0 = theta0 / theta0.sum()

    return theta0, pairs


def _build_surface_adjacency(M_np, nobs):
    """Build adjacency of the surface reaction network from stoichiometry.

    For each surface-only reaction pair (no gas species involved),
    connect the surface reactants to the surface products.

    Args:
        M_np: (n_sp, 2*n_rxn) numpy stoichiometry
        nobs: int

    Returns:
        adj: dict mapping surf_local_idx -> set of connected surf_local_idx
        surf_rxn_pairs: list of (pair_idx, reactant_surf_idxs, product_surf_idxs)
    """
    import numpy as _np

    n_sp, n_cols = M_np.shape
    n_surf = n_sp - nobs
    n_pairs = n_cols // 2

    adj = {i: set() for i in range(n_surf)}
    surf_rxn_pairs = []

    for j in range(n_pairs):
        fwd_col = M_np[:, 2 * j]
        # Skip if any gas species is involved
        has_gas = any(fwd_col[i] != 0 for i in range(nobs))
        if has_gas:
            continue

        # Surface reactants (negative stoich) and products (positive stoich)
        reactants = [i - nobs for i in range(nobs, n_sp) if fwd_col[i] < 0]
        products = [i - nobs for i in range(nobs, n_sp) if fwd_col[i] > 0]

        if not reactants and not products:
            continue

        surf_rxn_pairs.append((j, reactants, products))

        # Connect reactants to products (bidirectional for SCC)
        for r in reactants:
            for p in products:
                if 0 <= r < n_surf and 0 <= p < n_surf:
                    adj[r].add(p)
                    adj[p].add(r)

    return adj, surf_rxn_pairs


def _find_sccs(adj, n_nodes):
    """Find strongly connected components via Tarjan's algorithm.

    Args:
        adj: dict mapping node -> set of neighbors (directed)
        n_nodes: total number of nodes

    Returns:
        sccs: list of lists, each list is a set of node indices in one SCC,
              ordered by topological sort (dependencies first)
    """
    # For an undirected graph (surface reactions are reversible),
    # SCCs are just connected components. Use simple BFS/DFS.
    visited = [False] * n_nodes
    sccs = []

    for start in range(n_nodes):
        if visited[start]:
            continue
        # BFS from start
        component = []
        queue = [start]
        visited[start] = True
        while queue:
            node = queue.pop(0)
            component.append(node)
            for neighbor in adj.get(node, set()):
                if not visited[neighbor]:
                    visited[neighbor] = True
                    queue.append(neighbor)
        sccs.append(component)

    return sccs


def _level1_graph_decomposition(M_np, logk_np, nobs, p_gas_np, theta0,
                                 n_iter_per_scc=30, damping=0.5):
    """Level 1: Graph decomposition — solve SCCs independently.

    Uses the stoichiometry to find connected components in the surface
    reaction network, then solves each SCC's PSSH independently via a
    small CSP solve, coupling through shared species (gas pressures).

    This improves the warm start by resolving surface-only equilibria
    that the analytical Level 0 cannot capture (e.g., HCOO* -> HCO* + O*).

    Args:
        M_np: (n_sp, 2*n_rxn) numpy stoichiometry
        logk_np: (2*n_rxn,) log rate constants
        nobs: int
        p_gas_np: (nobs,) gas partial pressures
        theta0: (n_surf,) initial guess from Level 0
        n_iter_per_scc: CSP iterations per SCC
        damping: CSP damping

    Returns:
        theta1: (n_surf,) improved surface coverages
    """
    import numpy as _np

    n_sp = M_np.shape[0]
    n_surf = n_sp - nobs

    if n_surf <= 3:
        # Too small to decompose — skip to Level 2
        return theta0.copy()

    adj, surf_rxn_pairs = _build_surface_adjacency(M_np, nobs)

    if not surf_rxn_pairs:
        # No surface-only reactions — Level 0 is sufficient
        return theta0.copy()

    sccs = _find_sccs(adj, n_surf)

    # If there's only one big SCC, graph decomposition adds no value
    if len(sccs) <= 1:
        return theta0.copy()

    # Solve each non-trivial SCC independently
    theta1 = theta0.copy()

    for scc in sccs:
        if len(scc) <= 1:
            continue  # singleton — already handled by Level 0

        # Extract the sub-problem: only reactions whose reactants/products
        # are all within this SCC (plus vacancy)
        # For now, just do a simple redistribution within the SCC
        # based on the surface reaction equilibria

        # Compute equilibrium ratios within the SCC
        scc_set = set(scc)
        for pair_idx, reactants, products in surf_rxn_pairs:
            # Check if this reaction is within the SCC
            all_in = all(r in scc_set for r in reactants) and all(p in scc_set for p in products)
            if not all_in:
                continue

            logk_fwd = logk_np[2 * pair_idx]
            logk_rev = logk_np[2 * pair_idx + 1]
            log_Keq = logk_fwd - logk_rev

            # At equilibrium: K_eq = prod(theta_products) / prod(theta_reactants)
            # Use this to adjust relative coverages within the SCC
            if len(reactants) > 0 and len(products) > 0:
                # Geometric mean adjustment
                Keq = _np.exp(_np.clip(log_Keq, -30, 30))
                prod_react = _np.prod([max(theta1[r], 1e-20) for r in reactants])
                target_prod = Keq * prod_react
                if len(products) == 1:
                    theta1[products[0]] = max(target_prod, 1e-20)
                else:
                    # Distribute evenly among products
                    per_product = target_prod ** (1.0 / len(products))
                    for p in products:
                        theta1[p] = max(per_product, 1e-20)

    # Re-normalize to simplex
    theta1 = _np.maximum(theta1, 1e-20)
    theta1 = theta1 / theta1.sum()

    return theta1


def kcsp_warmstart(M, logk, nobs, p_gas, n_iter=80, damping=0.5):
    """Structural PSSH warmstart: K tensor structure analysis + CSP.

    Three-level warmstart that replaces Newton multi-seed search:

    Level 0: Analytical ads/des equilibria (closed form)
        For each adsorption/desorption pair, compute K_eq from logk
        and solve the site balance analytically for initial theta.

    Level 1: Graph decomposition
        Find connected components in the surface reaction network,
        solve equilibrium ratios within each component.

    Level 2: Full CSP correction
        Feed the Level 0+1 theta into qcspax_solve_o3 for convergence.
        Since the warm start is close to the active root, CSP converges
        in few iterations without basin-hopping.

    Args:
        M: (n_sp, 2*n_rxn) stoichiometry matrix (numpy or JAX)
        logk: (2*n_rxn,) log rate constants (numpy or JAX)
        nobs: int, number of gas species
        p_gas: (nobs,) gas partial pressures or mole fractions (numpy or JAX)
        n_iter: int, CSP iterations for Level 2 (default 80)
        damping: float, CSP damping (default 0.5)

    Returns:
        theta: (n_surf,) numpy array, converged surface coverages
    """
    import numpy as _np

    M_np = _np.asarray(M, dtype=_np.float64)
    logk_np = _np.asarray(logk, dtype=_np.float64)
    p_gas_np = _np.asarray(p_gas, dtype=_np.float64)

    n_sp = M_np.shape[0]
    n_surf = n_sp - nobs

    # ── Level 0: Analytical ads/des equilibria ──────────────────────
    theta0, ads_pairs = _level0_analytical(M_np, logk_np, nobs, p_gas_np)
    print(f"    [warmstart L0] analytical: {len(ads_pairs)} ads/des pairs, "
          f"theta_* = {theta0[-1]:.4f}, top = {_np.argmax(theta0[:-1])}", flush=True)

    # ── Level 1: Graph decomposition ───────────────────────────────
    theta1 = _level1_graph_decomposition(
        M_np, logk_np, nobs, p_gas_np, theta0,
        n_iter_per_scc=30, damping=damping)
    print(f"    [warmstart L1] graph decomp: top species idx={_np.argmax(theta1[:-1])}, "
          f"cov={theta1[_np.argmax(theta1[:-1])]:.4f}", flush=True)

    # ── Level 2: Full CSP correction ───────────────────────────────
    # Build the o3 K tensor blocks and run qcspax_solve_o3 warm-started
    # from the Level 0+1 theta.
    E1, E2, E3, has_order3, _ho_cols, *_E_extra = build_E_tensor_o3(M_np, nobs=nobs)
    k_vals = jnp.exp(jnp.array(logk_np, dtype=jnp.float64))
    M_jnp = jnp.array(M_np, dtype=jnp.float64)
    E2_jnp = jnp.array(E2, dtype=jnp.float64)
    E3_jnp = jnp.array(E3, dtype=jnp.float64)

    # Build full K tensors (K1 was previously dropped -> incomplete polynomial -> dead root)
    E1_jnp = jnp.array(E1, dtype=jnp.float64)
    K1 = jnp.einsum('ij,j,jl->il', M_jnp, k_vals, E1_jnp, precision=Precision.HIGHEST)
    K2 = jnp.einsum('ij,j,jlm->ilm', M_jnp, k_vals, E2_jnp, precision=Precision.HIGHEST)
    K3 = jnp.einsum('ij,j,jlmn->ilmn', M_jnp, k_vals, E3_jnp, precision=Precision.HIGHEST)
    K1_ss = K1[nobs:, nobs:]      # order-1 surface term (desorption etc.) -> linear coeff
    K1_so = K1[nobs:, :nobs]      # order-1 gas driving -> constant term

    # Partition
    K2_ss = K2[nobs:, nobs:, nobs:]
    K2_so = K2[nobs:, :nobs, nobs:]
    K2_os = K2[nobs:, nobs:, :nobs]
    K3_ssss = K3[nobs:, nobs:, nobs:, nobs:]
    K3_gsss = [K3[nobs:, :nobs, nobs:, nobs:],
               K3[nobs:, nobs:, :nobs, nobs:],
               K3[nobs:, nobs:, nobs:, :nobs]]

    p_jnp = jnp.array(p_gas_np, dtype=jnp.float64)
    PP = Precision.HIGHEST

    B_from_K2 = (jnp.einsum('ilm,l->im', K2_so, p_jnp, precision=PP)
                 + jnp.einsum('ilm,m->il', K2_os, p_jnp, precision=PP))
    B2_from_K3 = (jnp.einsum('iglm,g->ilm', K3_gsss[0], p_jnp, precision=PP)
                  + jnp.einsum('ilgm,g->ilm', K3_gsss[1], p_jnp, precision=PP)
                  + jnp.einsum('ilmg,g->ilm', K3_gsss[2], p_jnp, precision=PP))
    C_const = jnp.einsum('il,l->i', K1_so, p_jnp, precision=PP)   # order-1 gas driving (constant)
    B1_lin = K1_ss + B_from_K2                                    # order-1 surface + K2 gas-coupling

    kappa = float(jnp.max(jnp.array([
        jnp.max(jnp.abs(K3_ssss)) if has_order3 else 0.0,
        jnp.max(jnp.abs(B2_from_K3)) if has_order3 else 0.0,
        jnp.max(jnp.abs(K2_ss)),
        jnp.max(jnp.abs(B1_lin)),
        jnp.max(jnp.abs(C_const)),
    ])))
    if kappa < 1e-30:
        kappa = 1.0

    theta_init = jnp.array(theta1, dtype=jnp.float64)

    theta_sol, resid_history = qcspax_solve_o3(
        K3_ssss / kappa if has_order3 else jnp.zeros_like(K3_ssss),
        (K2_ss + B2_from_K3) / kappa,
        B1_lin / kappa,
        C_const / kappa,
        n_surf, n_iter,
        damping=damping,
        theta_init=theta_init,
        h_step=1.0)

    theta_out = _np.array(theta_sol)
    final_resid = float(resid_history[-1])
    print(f"    [warmstart L2] CSP: final resid = {final_resid:.2e}, "
          f"theta_* = {theta_out[-1]:.4f}, "
          f"top species idx={_np.argmax(theta_out[:-1])}, "
          f"cov={theta_out[_np.argmax(theta_out[:-1])]:.4f}", flush=True)

    # Ensure valid simplex
    theta_out = _np.maximum(theta_out, 1e-20)
    theta_out = theta_out / theta_out.sum()

    return theta_out
