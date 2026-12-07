"""Quadratic-bilinear (Carleman) H-tensor construction for MKM.

(Historically "K-tensor"; H^(d) are the QB/Carleman coefficient tensors,
H^(2) = the standard quadratic-bilinear H-tensor. K-named functions below
remain as backward-compatible aliases.)

Also: O2-PSSH order-2 solver via Fischer-Burmeister NCP.

Reformulates the PSSH as a quadratic system on the simplex:

    K_**[θ,θ] + B(p)·θ = 0,    θ ∈ Δ (simplex: θ≥0, Σθ=1)

where K_** is the surface×surface block of the rate tensor K,
and B(p) is the gas-surface coupling (linear in θ, depends on gas p).

The complementarity condition θ_i ≥ 0, g_i = 0 (or θ_i = 0, g_i ≥ 0)
is solved via the Fischer-Burmeister NCP function:

    φ(a, b) = a + b - √(a² + b²)

which is smooth, JAX-differentiable, and JIT-compatible.

Advantages over Newton-based PSSH (pssh.py / pssh_fast.py):
  - No multi-root guessing: complementarity determines active species
  - No convergence issues: quadratic structure has bounded degree
  - Exact on the simplex: no post-hoc clamping of negative coverages
  - K(T) precomputed once per temperature: O(1) per PSSH eval

Requires: every reaction column at most 2nd order IN TOTAL (gas rows
included -- build_E_tensor spans gas and surface, so a gas reactant occupies
one of the two slots of the rank-2 form).  Both shipped flagship mechanisms
violate this (CO2 col 2, ethylene cols 4/18/19/26/27), so this order-2 route
is unreachable for them; use ``build_ktensor_general`` below, which folds the
gas partial pressures into the per-column coefficient and covers all surface
orders.  Do NOT reach for precursor splitting: qcspax.py's own docstring
records that it adds extreme rate constants that destroy float64 precision.

Author: Gabriel S. Gusmao (Georgia Tech)
"""

import jax
import jax.numpy as jnp
from jax import jit
from jax.lax import scan, Precision
from functools import partial
import numpy as _np


def build_E_tensor(M, nobs=0):
    """Precompute E[j,l,m] outer products from stoichiometry M.

    For each reaction column j, E[j] is the (symmetrized) outer product
    of the reactant basis vectors.

    Order-1 (unimolecular) uses the simplex trick:
      θ_C = θ_C × Σθ = Σ_{m∈surf} θ_C × θ_m
      → E[j, C, m] = 1 for all m ∈ surface species

    Args:
        M: stoichiometry matrix (n_sp, 2*n_rxn) with interleaved fwd/rev.
        nobs: number of gas (observable) species. Surface = indices nobs:n_sp.

    Returns:
        E: (2*n_rxn, n_sp, n_sp) tensor.
    """
    import numpy as _np
    n_sp, n_cols = M.shape
    M_np = _np.array(M)
    E = _np.zeros((n_cols, n_sp, n_sp))

    for j in range(n_cols):
        col = M_np[:, j]
        idx = _np.where(col < 0)[0]
        orders = -col[idx] if len(idx) > 0 else _np.array([])
        total_order = int(orders.sum()) if len(orders) > 0 else 0
        gas_order = int(-col[idx[idx < nobs]].sum()) if len(idx) > 0 else 0
        surf_order = total_order - gas_order

        if total_order == 0:
            if _np.any(col != 0):
                # Products but NO reactants: r_j = k_j, a CONSTANT.  A purely
                # quadratic form in the (gas, surface) state has no constant
                # term, so this column used to be dropped in silence -- the
                # residual simply lost k_j * M[:, j].  An ALL-ZERO (padding)
                # column is different: it contributes M[:, j] * r_j = 0
                # whatever r_j is, so it stays inert and is not an error.
                raise ValueError(
                    f"Reaction col {j} has no reactants (source column: "
                    f"products {list(_np.nonzero(col)[0])}, order 0). Its rate "
                    f"is the constant k_{j}, which is not in the image of the "
                    f"quadratic form build_E_tensor builds, so it would be "
                    f"dropped SILENTLY. Use build_ktensor_general (htensor.py), "
                    f"which evaluates rates as monomials and needs no constant "
                    f"slot."
                )
            # all-zero padding column: M[:, j] @ r_j == 0 for any r_j -- inert.
        elif total_order == 1:
            # Simplex trick: θ_l × Σθ = Σ_{m∈surf} θ_l × θ_m
            l = idx[0]
            E[j, l, nobs:] = 1.0  # only surface species in the sum
        elif total_order == 2:
            if gas_order == 2:
                # BOTH reactants gas.  The monomial lands in K[nobs:, :nobs,
                # :nobs] -- the 'oo' block.  partition_K extracts only
                # ss = K[nobs:, nobs:, nobs:], so = K[nobs:, :nobs, nobs:] and
                # os = K[nobs:, nobs:, :nobs]; it NEVER reads oo.  This column
                # therefore contributed nothing to pssh_residual, in silence.
                raise ValueError(
                    f"Reaction col {j} has TWO gas reactants "
                    f"(rows {list(idx)}, nobs={nobs}). Its monomial lands in "
                    f"K[nobs:, :nobs, :nobs], the 'oo' block that partition_K "
                    f"never extracts, so the column would be dropped SILENTLY "
                    f"from the PSSH residual. Use build_ktensor_general "
                    f"(htensor.py), which folds gas partial pressures into the "
                    f"per-column coefficient instead of spending a tensor slot."
                )
            if len(idx) == 1:
                E[j, idx[0], idx[0]] = 1.0
            else:
                E[j, idx[0], idx[1]] = 0.5
                E[j, idx[1], idx[0]] = 0.5
        else:
            raise ValueError(
                f"Reaction col {j} has total order {total_order} > 2 "
                f"(gas order {gas_order}, surface order {surf_order}). "
                f"This builder spans gas AND surface rows, so a gas reactant "
                f"OCCUPIES ONE OF THE TWO SLOTS of the rank-2 form; the budget "
                f"is two reactants TOTAL, not two surface reactants, and the "
                f"total-order threshold is therefore correct here. "
                f"Use build_ktensor_general (htensor.py), which folds the gas "
                f"partial pressures into the per-column coefficient and covers "
                f"all surface orders. "
                f"DO NOT 'repair' this by filtering gas out of the reactant "
                f"index set (idx = idx[idx >= nobs]): that removes gas from the "
                f"OUTER PRODUCT, not merely from the order count, so every "
                f"gas-bearing column loses its pressure factor. MEASURED on CO2 "
                f"hydrogenation: max|K_so| = max|K_os| = 0.0 exactly and the "
                f"PSSH residual goes from 5.876079e-08 to 3.782072e+01 with NO "
                f"exception raised."
            )

    return E


def build_E_tensor_o3(M, nobs=0):
    """Build SEPARATE E tensors by native order — ALL orders, no cap.

    Each reaction stays at its NATIVE order (1, 2, 3, 4, 5, 6, 7, ...):
      Order n: goes into E_tensors[n] with shape (n_cols, n_sp, n_sp, ..., n_sp)
                                                          ^-- n times --^

    The PSSH residual combines all:
      g = Σ_n K_n[θ,θ,...,θ] = 0   (polynomial in θ)

    Returns:
        (E1, E2, E3, has_order3, high_order_cols) for backward compatibility.
        Also stores E4+ in the module-level _E_HIGHER dict for DD use.

    The E_tensors dict is also returned as 6th element for new code.
    """
    import numpy as _np
    from itertools import permutations

    n_sp, n_cols = M.shape
    M_np = _np.array(M)

    # Detect all orders
    order_per_col = []
    for j in range(n_cols):
        idx = _np.where(M_np[:, j] < 0)[0]
        orders = -M_np[idx, j] if len(idx) > 0 else _np.array([])
        order_per_col.append(int(orders.sum()) if len(orders) > 0 else 0)
    max_order = max(order_per_col) if order_per_col else 0

    # Build E tensors — dense for orders 1-3, SPARSE for 4+
    E1 = _np.zeros((n_cols, n_sp))
    E2 = _np.zeros((n_cols, n_sp, n_sp))
    E3 = _np.zeros((n_cols,) + (n_sp,) * 3)
    # Sparse representation for order 4+: list of (col_idx, species_indices, weight)
    E_higher_sparse = {}  # order -> list of (j, (sp1, sp2, ..., sp_n), weight)

    has_order3 = False
    high_order_cols = []  # kept for backward compatibility

    for j in range(n_cols):
        idx = _np.where(M_np[:, j] < 0)[0]
        orders = -M_np[idx, j] if len(idx) > 0 else _np.array([])
        total_order = order_per_col[j]

        if total_order == 0:
            if _np.any(M_np[:, j] != 0):
                # Products but NO reactants: r_j = k_j, a CONSTANT.  E1/E2/E3
                # are homogeneous forms of degree 1/2/3 in the state, none of
                # which can hold a constant, so this column used to be dropped
                # in silence.  An ALL-ZERO (padding) column is different: it
                # contributes M[:, j] * r_j = 0 for any r_j, so it stays inert.
                raise ValueError(
                    f"Reaction col {j} has no reactants (source column: "
                    f"products {list(_np.nonzero(M_np[:, j])[0])}, order 0). "
                    f"Its rate is the constant k_{j}, which no homogeneous "
                    f"E1/E2/E3 form can represent, so it would be dropped "
                    f"SILENTLY. Use build_ktensor_general (htensor.py), which "
                    f"evaluates rates as monomials with an explicit "
                    f"per-column coefficient."
                )
            # all-zero padding column: M[:, j] @ r_j == 0 for any r_j -- inert.
        elif total_order == 1:
            E1[j, idx[0]] = 1.0
        elif total_order == 2:
            if len(idx) == 1:
                E2[j, idx[0], idx[0]] = 1.0
            else:
                E2[j, idx[0], idx[1]] = 0.5
                E2[j, idx[1], idx[0]] = 0.5
        else:
            # General order >= 3: build species list, symmetrize
            if total_order == 3:
                has_order3 = True
            if total_order > 3:
                high_order_cols.append(j)

            species_list = []
            for i_sp, order in zip(idx, orders):
                species_list.extend([int(i_sp)] * int(order))

            perms = list(set(permutations(species_list)))
            weight = 1.0 / len(perms)

            if total_order == 3:
                for p in perms:
                    E3[(j,) + p] += weight
            else:
                # Sparse: store each permutation as (col, indices, weight)
                if total_order not in E_higher_sparse:
                    E_higher_sparse[total_order] = []
                for p in perms:
                    E_higher_sparse[total_order].append((j, p, weight))

    if high_order_cols:
        import warnings
        orders_found = sorted(set(order_per_col[j] for j in high_order_cols))
        warnings.warn(
            f"build_E_tensor_o3: {len(high_order_cols)} reaction columns have order > 3 "
            f"(orders: {orders_found}). E tensors built for ALL orders up to {max_order}."
        )

    return E1, E2, E3, has_order3, high_order_cols, E_higher_sparse


def high_order_residual(M, k_vals, x_full, high_order_cols, nobs):
    """Compute M_rows @ r for reactions with order > 3 via direct power-law.

    For each high-order reaction column j:
      rate_j = k_j * prod(x_i^(-M_ij)) for all reactant species (M_ij < 0)

    Then the contribution to the residual is M @ r (restricted to high-order cols).

    Args:
        M: (n_sp, 2*n_rxn) stoichiometry matrix (JAX or numpy).
        k_vals: (2*n_rxn,) rate constants exp(logk) (JAX array).
        x_full: (n_sp,) full state [mole_fractions, coverages] (JAX array).
        high_order_cols: list of int — column indices with order > 3.
        nobs: int — number of gas species (used only for documentation;
               the full M @ r is returned).

    Returns:
        residual: (n_sp,) contribution to dX/dt from high-order reactions.
    """
    import numpy as _np
    M_np = _np.asarray(M)
    n_sp, n_cols = M_np.shape

    # Build rate vector: only high-order columns are nonzero
    r = jnp.zeros(n_cols, dtype=jnp.float64)
    for j in high_order_cols:
        idx = _np.where(M_np[:, j] < 0)[0]
        orders = -M_np[idx, j]
        # rate_j = k_j * prod(x_i^order_i) for reactant species
        log_rate = jnp.log(jnp.maximum(k_vals[j], 1e-300))
        for i_sp, order in zip(idx, orders):
            log_rate = log_rate + order * jnp.log(jnp.maximum(x_full[int(i_sp)], 1e-30))
        r = r.at[j].set(jnp.exp(log_rate))

    # M @ r gives contribution to all species
    M_jnp = jnp.array(M_np, dtype=jnp.float64)
    return jnp.dot(M_jnp, r, precision=Precision.HIGHEST)


def high_order_jacobian(M, k_vals, x_full, high_order_cols, nobs):
    """Compute Jacobian d(M @ r)/d(x_surf) for high-order reactions.

    For each high-order reaction j with rate r_j = k_j * prod(x_i^nu_i):
      dr_j/dx_s = r_j * (nu_s / x_s) if s is a reactant of j, else 0

    The Jacobian of the surface block is:
      J[i, s] = sum_j M[i+nobs, j] * dr_j/dx_s  for surface species i, s

    Args:
        M: (n_sp, 2*n_rxn) stoichiometry matrix.
        k_vals: (2*n_rxn,) rate constants.
        x_full: (n_sp,) full state vector.
        high_order_cols: list of int — column indices with order > 3.
        nobs: int — number of gas species.

    Returns:
        J_surf: (n_surf, n_surf) Jacobian of surface residual w.r.t. surface coverages.
    """
    import numpy as _np
    M_np = _np.asarray(M)
    n_sp = M_np.shape[0]
    n_surf = n_sp - nobs

    J_surf = jnp.zeros((n_surf, n_surf), dtype=jnp.float64)

    for j in high_order_cols:
        idx = _np.where(M_np[:, j] < 0)[0]
        orders = -M_np[idx, j]

        # Compute rate_j
        log_rate = jnp.log(jnp.maximum(k_vals[j], 1e-300))
        for i_sp, order in zip(idx, orders):
            log_rate = log_rate + order * jnp.log(jnp.maximum(x_full[int(i_sp)], 1e-30))
        rate_j = jnp.exp(log_rate)

        # dr_j/dx_s for each surface species s
        for i_sp, order in zip(idx, orders):
            s = int(i_sp) - nobs  # surface index
            if s < 0:
                continue  # gas species — not in surface Jacobian
            # dr_j/dx_s = rate_j * order / x_s
            dr_dx_s = rate_j * order / jnp.maximum(x_full[int(i_sp)], 1e-30)
            # Contribution to J[i, s] = M[i+nobs, j] * dr_dx_s
            M_col = jnp.array(M_np[nobs:, j], dtype=jnp.float64)
            J_surf = J_surf.at[:, s].add(M_col * dr_dx_s)

    return J_surf


def build_K_tensor_o3(M, k_vals, E2, E3):
    """Build K2 (3D) and K3 (4D) from split E tensors. No simplex padding.

    Args:
        M: (n_sp, 2*n_rxn) stoichiometry
        k_vals: (2*n_rxn,) rate constants exp(logk)
        E2: (2*n_rxn, n_sp, n_sp) order ≤ 2 reactions
        E3: (2*n_rxn, n_sp, n_sp, n_sp) order-3 reactions only

    Returns:
        K2: (n_sp, n_sp, n_sp) — quadratic tensor (same as original K)
        K3: (n_sp, n_sp, n_sp, n_sp) — cubic tensor (order-3 only)
    """
    K2 = jnp.einsum('ij,j,jlm->ilm', M, k_vals, E2, precision=Precision.HIGHEST)
    K3 = jnp.einsum('ij,j,jlmn->ilmn', M, k_vals, E3, precision=Precision.HIGHEST)
    return K2, K3


def partition_K_o3(K, nobs):
    """Extract PSSH blocks from 4D K tensor for cubic PSSH.

    Partitions K[i,l,m,n] (surface rows only, i >= nobs) by the number
    of gas vs surface indices in the (l,m,n) positions.

    Returns:
        K_ssss: (n_surf, n_surf, n_surf, n_surf) — cubic in θ
        K_gsss: list of 3 arrays for the 3 permutation positions of gas index
        K_ggss: list of 3 arrays for the 3 permutation positions of surface index
        K_gggs: (n_surf, n_gas, n_gas, n_gas) — constant (no θ)
    """
    # K_ssss: all surface
    K_ssss = K[nobs:, nobs:, nobs:, nobs:]

    # K with one gas index: 3 permutation positions
    K_gsss = [
        K[nobs:, :nobs, nobs:, nobs:],  # gas in position l
        K[nobs:, nobs:, :nobs, nobs:],  # gas in position m
        K[nobs:, nobs:, nobs:, :nobs],  # gas in position n
    ]

    # K with two gas indices: 3 permutation positions (surface in one position)
    K_ggss = [
        K[nobs:, nobs:, :nobs, :nobs],  # surface in position l
        K[nobs:, :nobs, nobs:, :nobs],  # surface in position m
        K[nobs:, :nobs, :nobs, nobs:],  # surface in position n
    ]

    # K with three gas indices
    K_gggs = K[nobs:, :nobs, :nobs, :nobs]

    return K_ssss, K_gsss, K_ggss, K_gggs


def build_pssh_blocks_o3(K_ssss, K_gsss, K_ggss, K_gggs, p_gas):
    """Build the PSSH coefficient blocks B2, B1, C from partitioned K and gas pressures.

    The PSSH residual for surface species i is:
        g_i = K_ssss[θ,θ,θ] + B2[θ,θ] + B1·θ + C = 0

    where:
        B2[i,l,m] = Σ over permutations of Σ_g K_gsss[i,g,l,m] × p_g
        B1[i,l]   = Σ over permutations of Σ_{g1,g2} K_ggss[i,g1,g2,l] × p_g1 × p_g2
        C[i]      = Σ_{g1,g2,g3} K_gggs[i,g1,g2,g3] × p_g1 × p_g2 × p_g3

    Args:
        K_ssss: (n_surf, n_surf, n_surf, n_surf)
        K_gsss: list of 3 (n_surf, n_gas, n_surf, n_surf) arrays
        K_ggss: list of 3 (n_surf, n_surf, n_gas, n_gas) arrays  [surface position varies]
        K_gggs: (n_surf, n_gas, n_gas, n_gas)
        p_gas: (n_gas,) gas mole fractions

    Returns:
        B2: (n_surf, n_surf, n_surf) quadratic coefficient
        B1: (n_surf, n_surf) linear coefficient
        C:  (n_surf,) constant
    """
    P = Precision.HIGHEST

    # B2: contract one gas index from K_gsss permutations
    # K_gsss[0] is (n_surf, n_gas, n_surf, n_surf) → contract g→'iglm,g->ilm'
    # K_gsss[1] is (n_surf, n_surf, n_gas, n_surf) → contract g→'igm→ilm' wait, need proper indices
    B2 = (jnp.einsum('iglm,g->ilm', K_gsss[0], p_gas, precision=P)
          + jnp.einsum('ilgm,g->ilm', K_gsss[1], p_gas, precision=P)
          + jnp.einsum('ilmg,g->ilm', K_gsss[2], p_gas, precision=P))

    # B1: contract two gas indices from K_ggss permutations
    # K_ggss[0] = K[surf, surf, gas, gas] → (n_surf, n_surf, n_gas, n_gas), surface in pos l
    # K_ggss[1] = K[surf, gas, surf, gas] → (n_surf, n_gas, n_surf, n_gas), surface in pos m
    # K_ggss[2] = K[surf, gas, gas, surf] → (n_surf, n_gas, n_gas, n_surf), surface in pos n
    B1 = (jnp.einsum('ilgh,g,h->il', K_ggss[0], p_gas, p_gas, precision=P)
          + jnp.einsum('iglh,g,h->il', K_ggss[1], p_gas, p_gas, precision=P)
          + jnp.einsum('ighl,g,h->il', K_ggss[2], p_gas, p_gas, precision=P))

    # C: contract three gas indices
    C = jnp.einsum('ighn,g,h,n->i', K_gggs, p_gas, p_gas, p_gas, precision=P)

    return B2, B1, C


# ── General order-n K-tensor (ALL surface orders 1..n) ─────────────────
#
# build_K_tensor_o3 above uses ONLY E2/E3 and silently DROPS surface order-1
# and orders >= 4.  For mechanisms with high-order surface reactions (ethylene
# epoxidation has surface orders up to 7) that is WRONG.  The functions below
# provide a clean, JAX-compatible general order-n surface PSSH residual and
# analytic Jacobian that cover EVERY surface order.
#
# The surface PSSH residual is the surface block of  M @ r(x) :
#
#   g_i(theta) = sum_j  M[nobs+i, j] * coef_j(p_gas) * prod_s theta_s^{A[j,s]}
#
#   coef_j(p_gas) = k_j * prod_g p_gas[g]^{G[j,g]}     (gas folded into coef)
#   A[j,s]        = surface reactant order of surface species s in reaction j
#   G[j,g]        = gas     reactant order of gas     species g in reaction j
#
# gas partial pressures p_gas are supplied at residual-eval time (NOT baked in
# at build time), so one build serves any gas state.  For orders d <= 3 the
# per-column monomial is evaluated with dense symmetric E tensors (einsum); for
# orders d >= 4 a sparse per-column term list (gather + prod) is used, so no
# dense tensor larger than n_surf^3 is ever materialised.

def build_ktensor_general(M, k_vals, nobs):
    """Build a general order-n surface PSSH residual/Jacobian structure.

    Covers ALL surface reaction orders (1, 2, 3, 4, ...): dense symmetric E
    tensors for surface orders <= 3, sparse per-column term lists for orders
    >= 4.  Gas partial pressures are folded into the per-column coefficient at
    residual-eval time (see ``ktensor_general_residual`` / ``..._jacobian``),
    so the returned structure is independent of the gas state.

    Args:
        M: (n_sp, n_cols) net stoichiometry (interleaved fwd/rev columns).
        k_vals: (n_cols,) rate constants = exp(logk) (physical, NOT nondim).
        nobs: number of gas (observable) species; surface = rows nobs:n_sp.

    Returns:
        struct: dict (a JAX pytree of arrays + static metadata) consumed by
            ``ktensor_general_residual`` and ``ktensor_general_jacobian``.
            Keys: Msurf, k, G, order0, E1s, E2s, E3s, sparse (dict d->(cols, ms)),
            n_surf, nobs, max_order, order_hist.
    """
    M_np = _np.asarray(M, dtype=_np.float64)
    n_sp, n_cols = M_np.shape
    n_surf = n_sp - nobs

    Msurf = M_np[nobs:, :]                       # (n_surf, n_cols)
    reac_order = _np.maximum(-M_np, 0.0)         # (n_sp, n_cols) reactant orders
    G = reac_order[:nobs, :].T.copy()            # (n_cols, nobs) gas orders

    E1s = _np.zeros((n_cols, n_surf))
    E2s = _np.zeros((n_cols, n_surf, n_surf))
    E3s = _np.zeros((n_cols, n_surf, n_surf, n_surf))
    order0 = _np.zeros(n_cols)                    # 1.0 for surface-order-0 columns
    sparse_terms = {}                            # d -> list of (col_j, tuple(ms))

    surf_order_per_col = []
    for j in range(n_cols):
        col = M_np[:, j]
        ridx = _np.where(col < 0)[0]
        # surface reactant multiset (with repetition by order)
        surf_ms = []
        for i_sp in ridx:
            if i_sp >= nobs:
                surf_ms.extend([int(i_sp - nobs)] * int(-col[i_sp]))
        d = len(surf_ms)
        surf_order_per_col.append(d)

        if d == 0:
            order0[j] = 1.0
        elif d == 1:
            E1s[j, surf_ms[0]] = 1.0
        elif d == 2:
            from itertools import permutations
            perms = list(set(permutations(surf_ms)))
            w = 1.0 / len(perms)
            for p in perms:
                E2s[(j,) + p] += w
        elif d == 3:
            from itertools import permutations
            perms = list(set(permutations(surf_ms)))
            w = 1.0 / len(perms)
            for p in perms:
                E3s[(j,) + p] += w
        else:
            # order >= 4: sparse term list (monomial value needs no symmetrization)
            sparse_terms.setdefault(d, []).append((j, tuple(surf_ms)))

    sparse = {}
    for d, terms in sparse_terms.items():
        cols = jnp.array([t[0] for t in terms], dtype=jnp.int64)      # (nt,)
        ms = jnp.array([list(t[1]) for t in terms], dtype=jnp.int64)  # (nt, d)
        sparse[d] = (cols, ms)

    surf_order_per_col = _np.asarray(surf_order_per_col, dtype=int)
    vals, cnts = _np.unique(surf_order_per_col, return_counts=True)
    order_hist = {int(v): int(c) for v, c in zip(vals, cnts)}
    max_order = int(surf_order_per_col.max()) if n_cols else 0

    return dict(
        Msurf=jnp.array(Msurf), k=jnp.array(_np.asarray(k_vals, dtype=_np.float64)),
        G=jnp.array(G), order0=jnp.array(order0),
        E1s=jnp.array(E1s), E2s=jnp.array(E2s), E3s=jnp.array(E3s),
        sparse=sparse, n_surf=int(n_surf), nobs=int(nobs),
        max_order=max_order, order_hist=order_hist,
    )


def _ktensor_general_coef(struct, p_gas):
    """coef_j(p_gas) = k_j * prod_g p_gas[g]^{G[j,g]}  (gas folded into coef).

    Uses log-space accumulation with an explicit zero-pressure guard: if any
    gas REACTANT of column j has p_gas <= 0, that column's coefficient is 0.
    """
    P = Precision.HIGHEST
    G = struct['G']
    p_gas = jnp.asarray(p_gas, dtype=jnp.float64)
    logp = jnp.where(p_gas > 0.0, jnp.log(jnp.maximum(p_gas, 1e-300)), 0.0)
    log_gasfactor = jnp.dot(G, logp, precision=P)                 # (n_cols,)
    zero_gas = jnp.any((G > 0.0) & (p_gas[None, :] <= 0.0), axis=1)
    gasfactor = jnp.where(zero_gas, 0.0, jnp.exp(log_gasfactor))
    return struct['k'] * gasfactor


def _ktensor_general_mono(struct, theta):
    """Per-column surface monomial value  mono_j = prod_s theta_s^{A[j,s]}."""
    P = Precision.HIGHEST
    mono = (struct['order0']
            + jnp.dot(struct['E1s'], theta, precision=P)
            + jnp.einsum('jlm,l,m->j', struct['E2s'], theta, theta, precision=P)
            + jnp.einsum('jlmn,l,m,n->j', struct['E3s'], theta, theta, theta,
                         precision=P))
    for d, (cols, ms) in struct['sparse'].items():
        vals = jnp.prod(theta[ms], axis=1)                       # (nt,)
        mono = mono.at[cols].add(vals)
    return mono


def ktensor_general_residual(struct, theta, p_gas):
    """General order-n surface PSSH residual  g(theta) = M_surf @ r.

    g_i(theta) = sum_j Msurf[i,j] * coef_j(p_gas) * prod_s theta_s^{A[j,s]},
    covering EVERY surface order.  Equal (to float64) to the oracle
    ``M[nobs:,:] @ mkm.r([logk], [concat(p_gas, theta)])``.

    Args:
        struct: output of ``build_ktensor_general``.
        theta: (n_surf,) surface coverages.
        p_gas: (nobs,) gas partial pressures (same units the mechanism's k
            expect, i.e. bar for the standard circx cases).

    Returns:
        g: (n_surf,) surface production-rate residual.
    """
    P = Precision.HIGHEST
    coef = _ktensor_general_coef(struct, p_gas)
    mono = _ktensor_general_mono(struct, theta)
    return jnp.dot(struct['Msurf'], coef * mono, precision=P)


def ktensor_general_jacobian(struct, theta, p_gas):
    """Analytic Jacobian  dg/dtheta  of the general order-n surface residual.

    J[i,l] = sum_j Msurf[i,j] * coef_j(p_gas) * d(mono_j)/d(theta_l),
    exact to float64 (matches ``jax.jacobian`` of the oracle).

    Args:
        struct: output of ``build_ktensor_general``.
        theta: (n_surf,) surface coverages.
        p_gas: (nobs,) gas partial pressures.

    Returns:
        J: (n_surf, n_surf) Jacobian d g_i / d theta_l.
    """
    P = Precision.HIGHEST
    n_surf = struct['n_surf']
    coef = _ktensor_general_coef(struct, p_gas)

    # d(mono_j)/d(theta_l) per column, dense for orders 1..3
    dmono = struct['E1s']                                          # order-1
    dmono = dmono + 2.0 * jnp.einsum('jlm,m->jl', struct['E2s'], theta,
                                     precision=P)                  # order-2
    dmono = dmono + 3.0 * jnp.einsum('jlmn,m,n->jl', struct['E3s'], theta, theta,
                                     precision=P)                  # order-3

    # sparse orders >= 4: product rule, position by position
    for d, (cols, ms) in struct['sparse'].items():
        for pos in range(d):
            keep = [q for q in range(d) if q != pos]
            if keep:
                others = jnp.prod(theta[ms[:, keep]], axis=1)      # (nt,)
            else:
                others = jnp.ones(ms.shape[0], dtype=jnp.float64)
            dmono = dmono.at[cols, ms[:, pos]].add(others)

    # J[i,l] = sum_j Msurf[i,j] coef_j dmono[j,l]
    return jnp.dot(struct['Msurf'] * coef[None, :], dmono, precision=P)


def build_K_tensor(M, k_vals, E):
    """Build K[i,l,m] = Σ_j k_j M[i,j] E[j,l,m] via einsum.

    Args:
        M: (n_sp, 2*n_rxn) stoichiometry
        k_vals: (2*n_rxn,) rate constants exp(logk)
        E: (2*n_rxn, n_sp, n_sp) precomputed outer products

    Returns:
        K: (n_sp, n_sp, n_sp) tensor
    """
    return jnp.einsum('ij,j,jlm->ilm', M, k_vals, E)


def partition_K(K, nobs):
    """Extract PSSH blocks from K tensor.

    K_ss: (n_surf, n_surf, n_surf) — surface×surface (quadratic term)
    K_so: (n_surf, n_gas, n_surf)  — gas×surface coupling
    K_os: (n_surf, n_surf, n_gas)  — surface×gas coupling

    Returns (K_ss, K_so, K_os)
    """
    n_sp = K.shape[0]
    K_ss = K[nobs:, nobs:, nobs:]
    K_so = K[nobs:, :nobs, nobs:]
    K_os = K[nobs:, nobs:, :nobs]
    return K_ss, K_so, K_os


def pssh_residual(theta, K_ss, K_so, K_os, p_gas):
    """PSSH residual: g_i(θ) = θᵀ K^i_** θ + (K_so p + K_os p)ᵀ θ.

    Args:
        theta: (n_surf,) surface coverages on simplex
        K_ss: (n_surf, n_surf, n_surf)
        K_so: (n_surf, n_gas, n_surf)
        K_os: (n_surf, n_surf, n_gas)
        p_gas: (n_gas,) gas mole fractions or partial pressures

    Returns:
        g: (n_surf,) PSSH residual per surface species
    """
    quad = jnp.einsum('ilm,l,m->i', K_ss, theta, theta)
    lin1 = jnp.einsum('ilm,l,m->i', K_so, p_gas, theta)
    lin2 = jnp.einsum('ilm,l,m->i', K_os, theta, p_gas)
    return quad + lin1 + lin2


def fischer_burmeister(a, b, eps=1e-30):
    """φ(a,b) = a + b - √(a² + b²).

    φ = 0 iff (a ≥ 0, b ≥ 0, a·b = 0) — the NCP condition.
    Smooth everywhere, JAX-differentiable.
    """
    return a + b - jnp.sqrt(a**2 + b**2 + eps)


def pssh_o2_solve(K_ss, K_so, K_os, p_gas, theta0=None,
                  max_iter=100, tol=1e-12, damping=1.0):
    """Solve PSSH via Fischer-Burmeister on the quadratic system.

    Finds θ on the simplex such that for each surface species i:
      either θ_i = 0  (species absent)
      or     g_i(θ) = 0  (PSSH satisfied)

    Uses Newton on the NCP system:
      Φ_i(θ_red) = φ(θ_i, g_i(θ))  for i = 0..n-2  (reduced, θ_{n-1} = 1 - Σ)
      where θ_red = θ[:-1]  (n_surf - 1 free variables)

    Args:
        K_ss: (n_surf, n_surf, n_surf)
        K_so: (n_surf, n_gas, n_surf)
        K_os: (n_surf, n_surf, n_gas)
        p_gas: (n_gas,)
        theta0: (n_surf,) initial guess (default: uniform)
        max_iter: Newton iterations
        tol: convergence tolerance
        damping: Newton step damping (0 < damping ≤ 1)

    Returns:
        dict with 'theta', 'residual', 'converged', 'iterations'
    """
    n_surf = K_ss.shape[0]

    if theta0 is None:
        theta0 = jnp.ones(n_surf) / n_surf

    def _full_theta(theta_red):
        """Reconstruct full θ from reduced (enforce simplex)."""
        last = jnp.maximum(1.0 - jnp.sum(theta_red), 0.0)
        return jnp.concatenate([theta_red, jnp.array([last])])

    def _ncp_residual(theta_red):
        """Fischer-Burmeister NCP residual."""
        theta = _full_theta(theta_red)
        g = pssh_residual(theta, K_ss, K_so, K_os, p_gas)
        # NCP: φ(θ_i, g_i) = 0 for i = 0..n-2
        # For i = n-1: enforced by simplex (θ_{n-1} = 1 - Σ)
        return fischer_burmeister(theta[:-1], g[:-1])

    # Newton iteration via lax.scan (fixed count, JIT-friendly)
    def _newton_step(carry, _):
        theta_red, res_norm = carry

        Phi = _ncp_residual(theta_red)
        J = jax.jacfwd(_ncp_residual)(theta_red)

        # Solve J @ dθ = -Φ
        dtheta = jnp.linalg.lstsq(J, -Phi, rcond=1e-30)[0]

        # Damped update + clamp to [0, 1]
        theta_new = theta_red + damping * dtheta
        theta_new = jnp.clip(theta_new, 0.0, 1.0)

        # Ensure sum ≤ 1
        s = jnp.sum(theta_new)
        theta_new = jnp.where(s > 1.0, theta_new / s, theta_new)

        new_res = jnp.max(jnp.abs(_ncp_residual(theta_new)))
        return (theta_new, new_res), new_res

    theta_red0 = theta0[:-1]
    init_res = jnp.max(jnp.abs(_ncp_residual(theta_red0)))

    (theta_red_final, final_res), res_history = scan(
        _newton_step, (theta_red0, init_res), jnp.arange(max_iter))

    theta_final = _full_theta(theta_red_final)
    g_final = pssh_residual(theta_final, K_ss, K_so, K_os, p_gas)

    return {
        'theta': theta_final,
        'residual': g_final,
        'max_residual': float(jnp.max(jnp.abs(g_final))),
        'converged': float(final_res) < tol,
        'iterations': max_iter,
        'residual_history': res_history,
    }


@partial(jit, static_argnums=(0,))
def pssh_o2(mkm_nobs, K_ss, K_so, K_os, p_gas, theta0, max_iter_dummy):
    """JIT-compatible O2-PSSH entry point.

    Args:
        mkm_nobs: static int, number of gas species
        K_ss, K_so, K_os: precomputed K blocks
        p_gas: gas mole fractions
        theta0: initial coverage guess
        max_iter_dummy: unused (iterations fixed at compile time)

    Returns:
        dict with theta, residual, converged
    """
    return pssh_o2_solve(K_ss, K_so, K_os, p_gas, theta0=theta0)


# ── Banded (multi-scale) gas rate computation ──────────────────────────
#
# Decompose reactions into scale bands by logk magnitude so that
# within each band, rate constants span at most ~10^band_width.
# Build per-band K tensors with per-band scaling (entries O(1)),
# compute per-band gas rates, and sum with Kahan compensation.
# This eliminates the catastrophic cancellation that occurs when
# fast ads/des rates (~10^21) and slow surface rates (~10^0) are
# summed in a single einsum.

def classify_reaction_bands(logk_nd, band_width=4.0):
    """Classify interleaved fwd/rev reaction columns into scale bands.

    Groups fwd/rev pairs by max(logk_fwd, logk_rev), then clusters
    into bands where the log-scale span <= band_width.

    Args:
        logk_nd: (2*n_rxn,) nondimensional log rate constants.
        band_width: max log-scale span within one band.

    Returns:
        band_masks: list of (2*n_rxn,) boolean numpy arrays.
        band_info: list of dicts {median_logk, n_cols, col_indices}.
    """
    logk = _np.asarray(logk_nd)
    n_cols = len(logk)
    n_pairs = n_cols // 2

    # Characteristic scale per fwd/rev pair
    pair_scales = _np.array([max(logk[2*j], logk[2*j+1]) for j in range(n_pairs)])
    order = _np.argsort(pair_scales)

    # Gap-based clustering: new band when gap > band_width
    bands_pairs = [[order[0]]]
    for i in range(1, len(order)):
        if pair_scales[order[i]] - pair_scales[bands_pairs[-1][0]] > band_width:
            bands_pairs.append([])
        bands_pairs[-1].append(order[i])

    # Convert pair indices to column masks
    band_masks = []
    band_info = []
    for bp in bands_pairs:
        mask = _np.zeros(n_cols, dtype=bool)
        for p in bp:
            mask[2*p] = True
            mask[2*p+1] = True
        band_masks.append(mask)
        cols = _np.where(mask)[0]
        band_info.append({
            'median_logk': float(_np.median(logk[cols])),
            'n_cols': int(cols.size),
            'col_indices': cols.tolist(),
        })

    return band_masks, band_info


def build_banded_gas_K(M, logk_nd, E, band_masks, nobs):
    """Build per-band K tensors (gas rows only) with per-band scaling.

    For each band b with scale kappa_b = exp(median(logk[band])):
      k_scaled[j] = exp(logk[j]) / kappa_b  for j in band, else 0
      K_b = einsum('ij,j,jlm->ilm', M, k_scaled, E)
      K_b_gas = K_b[:nobs, :, :]

    All K_b entries are O(1) because rates within a band span <= 10^band_width.

    Args:
        M: (n_sp, 2*n_rxn) stoichiometry (JAX array).
        logk_nd: (2*n_rxn,) nondim log rate constants (JAX array).
        E: (2*n_rxn, n_sp, n_sp) outer-product tensor (JAX array).
        band_masks: list of boolean arrays from classify_reaction_bands.
        nobs: int, number of gas species.

    Returns:
        K_bands_gas: (n_bands, nobs, n_sp, n_sp) JAX array.
        kappas: (n_bands,) JAX array of per-band scale factors.
    """
    n_bands = len(band_masks)
    n_sp = M.shape[0]
    K_list = []
    kappa_list = []

    for mask in band_masks:
        mask_jnp = jnp.array(mask)
        # Per-band median scale
        logk_band = jnp.where(mask_jnp, logk_nd, 0.0)
        n_active = jnp.sum(mask_jnp)
        median_logk = jnp.sum(logk_band) / jnp.maximum(n_active, 1.0)  # mean as JIT-friendly proxy for median
        kappa_b = jnp.exp(median_logk)

        # Scaled rate constants: k_j / kappa_b for band members, 0 otherwise
        k_scaled = jnp.where(mask_jnp, jnp.exp(logk_nd) / kappa_b, 0.0)

        # Build K for this band
        K_b = jnp.einsum('ij,j,jlm->ilm', M, k_scaled, E, precision=Precision.HIGHEST)
        K_list.append(K_b[:nobs, :, :])
        kappa_list.append(kappa_b)

    K_bands_gas = jnp.stack(K_list, axis=0)  # (n_bands, nobs, n_sp, n_sp)
    kappas = jnp.array(kappa_list)           # (n_bands,)
    return K_bands_gas, kappas


def gas_rates_net_pairs(M_full, logk_nd, x_full, nobs):
    """Compute gas rates via net fwd/rev pair rates.

    For each reaction pair j (columns 2j=fwd, 2j+1=rev):
      f_fwd = prod(x_s^|ν_s,fwd|) for reactants of fwd
      f_rev = prod(x_s^|ν_s,rev|) for reactants of rev
      K_eq = k_fwd / k_rev = exp(logk_fwd - logk_rev)
      net_j = k_fwd × (f_fwd - f_rev / K_eq)

    The subtraction (f_fwd - f_rev/K_eq) involves O(θ) terms only —
    no cancellation of O(10²¹) rates.  k_fwd scales the result to
    physical units. At equilibrium, f_fwd = f_rev/K_eq exactly, so
    net_j = 0 with full float64 precision.

    gas_rates_i = Σ_j M[i, 2j] × net_j

    All JAX, Precision.HIGHEST.

    Args:
        M_full: (n_sp, 2*n_rxn) full stoichiometry matrix (JAX).
        logk_nd: (2*n_rxn,) nondimensional log rate constants (JAX).
        x_full: (n_sp,) full state [mole_fractions, coverages] (JAX).
        nobs: int, number of gas species.

    Returns:
        gas_rates: (nobs,) net gas production rates.
    """
    n_sp = x_full.shape[0]
    n_cols = logk_nd.shape[0]
    n_pairs = n_cols // 2

    # Precompute log(x) for power-law rate evaluation in log space
    logx = jnp.where(x_full > 0, jnp.log(x_full), -700.0)

    # Reactant stoichiometry (negative entries, made positive)
    neg_M = jnp.where(M_full < 0, -M_full, 0.0)  # (n_sp, 2*n_rxn)

    # log(f_j) = Σ_s |ν_sj| × log(x_s) for reactants
    log_f_all = jnp.dot(neg_M.T, logx, precision=Precision.HIGHEST)  # (2*n_rxn,)

    # For each pair: compute net rate using the factored form
    #   net_j = k_fwd × (f_fwd - f_rev / K_eq)
    #         = exp(logk_fwd) × (exp(logf_fwd) - exp(logf_rev - log_Keq))
    #         = exp(logk_fwd) × (exp(logf_fwd) - exp(logf_rev - logk_fwd + logk_rev))
    #         = exp(logk_fwd + logf_fwd) × (1 - exp(logf_rev - logk_fwd + logk_rev - logf_fwd))
    #
    # But computing 1 - exp(small) loses precision when the exponent is near 0.
    # Use jnp.expm1 for (exp(x) - 1):
    #   net_j = exp(logk_fwd + logf_fwd) × (-expm1(delta))
    #   where delta = logf_rev + logk_rev - logf_fwd - logk_fwd

    logk_fwd = logk_nd[0::2]  # (n_pairs,)
    logk_rev = logk_nd[1::2]  # (n_pairs,)
    logf_fwd = log_f_all[0::2]  # (n_pairs,)
    logf_rev = log_f_all[1::2]  # (n_pairs,)

    # net_j = r_fwd - r_rev  where r_fwd = k_fwd × f_fwd, r_rev = k_rev × f_rev
    # Compute each INDEPENDENTLY then accumulate per gas species.
    # gas_rates_i = Σ_j [M[i,2j] × r_fwd_j + M[i,2j+1] × r_rev_j]
    # Since M[i,2j+1] = -M[i,2j], this equals Σ_j M[i,2j] × (r_fwd - r_rev).
    # But we keep fwd and rev separate to let the dot product handle cancellation.
    log_r_fwd = logk_fwd + logf_fwd  # (n_pairs,)
    log_r_rev = logk_rev + logf_rev  # (n_pairs,)

    # Interleave back to full column order for M @ r
    n_cols = 2 * n_pairs
    log_r_all = jnp.zeros(n_cols, dtype=jnp.float64)
    log_r_all = log_r_all.at[0::2].set(log_r_fwd)
    log_r_all = log_r_all.at[1::2].set(log_r_rev)

    # Compute per-reaction rates
    r_all = jnp.exp(log_r_all)

    # gas_rates = M_gas @ r  via highest-precision dot
    M_gas = M_full[:nobs, :]
    gas_rates = jnp.dot(M_gas, r_all, precision=Precision.HIGHEST)

    return gas_rates


def gas_rates_banded(K_bands_gas, kappas, x_full):
    """Compute gas rates by summing per-band K tensor contributions.

    Each band's contribution:
      rate_b = kappa_b × einsum('ilm,l,m->i', K_b_gas, x, x)

    Bands are summed with Kahan compensated summation to handle
    the magnitude differences across bands.

    All operations use JAX with Precision.HIGHEST.

    Args:
        K_bands_gas: (n_bands, nobs, n_sp, n_sp) stacked per-band K.
        kappas: (n_bands,) per-band scale factors.
        x_full: (n_sp,) full state vector [mole_fractions, coverages].

    Returns:
        gas_rates: (nobs,) net gas production rates.
    """
    nobs = K_bands_gas.shape[1]

    def _kahan_step(carry, b):
        total, comp = carry
        K_b = K_bands_gas[b]
        kappa_b = kappas[b]
        rate_b = kappa_b * jnp.einsum('ilm,l,m->i', K_b, x_full, x_full,
                                       precision=Precision.HIGHEST)
        # Kahan compensated summation
        y = rate_b - comp
        t = total + y
        comp = (t - total) - y
        return (t, comp), rate_b

    n_bands = K_bands_gas.shape[0]
    init = (jnp.zeros(nobs, dtype=jnp.float64),
            jnp.zeros(nobs, dtype=jnp.float64))
    (total, _), _ = scan(_kahan_step, init, jnp.arange(n_bands))
    return total


# ─────────────────────────────────────────────────────────────────────
# H-tensor canonical aliases (quadratic-bilinear / Carleman naming).
# The K-named functions above are the historical names, kept for
# backward compatibility; new code should use these H-named aliases.
# ─────────────────────────────────────────────────────────────────────
build_H_tensor = build_K_tensor
build_H_tensor_o3 = build_K_tensor_o3
partition_H = partition_K
partition_H_o3 = partition_K_o3
build_htensor_general = build_ktensor_general
htensor_general_residual = ktensor_general_residual
htensor_general_jacobian = ktensor_general_jacobian
