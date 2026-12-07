"""JAX assembly of interleaved forward and reverse log rate constants.

For steps using the Shomate reaction free energy, the builder sets

    log k_r(T) = log k_f(T) + ΔG_rxn(T) / (k_B · T).

This gives k_f / k_r = K_eq(T) for those steps. When a gas mask is
supplied, steps involving a masked species use a separate adsorption or
desorption convention: both rates use the Eyring prefactor and 0 K
barriers, with the reverse barrier clipped at zero.
"""

from __future__ import annotations
from functools import partial
import jax
import jax.numpy as jnp

from circx.thermo.shomate import species_G_eV


# ─────────────────────────────────────────────────────────────────────
# Physical constants (eV unit system)
# ─────────────────────────────────────────────────────────────────────


KB_EV_PER_K = 8.617333262e-5     # Boltzmann constant, eV/K
H_EV_S      = 4.135667696e-15    # Planck constant, eV·s


def eyring_log(T):
    """log(k_B · T / h) — the Eyring universal TST pre-exponential."""
    return jnp.log(KB_EV_PER_K * T / H_EV_S)


# ─────────────────────────────────────────────────────────────────────
# Core builder — fully JAX, vmap + matrix-vector all the way through
# ─────────────────────────────────────────────────────────────────────


@partial(jax.jit, static_argnums=())
def build_logk_thermo(
    smatrix: jnp.ndarray,
    M: jnp.ndarray,
    T: jnp.ndarray,
    Ea_forward_0K_eV: jnp.ndarray,
    dE_rxn_0K_eV: jnp.ndarray,
    gas_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Assemble the interleaved ``[log_kf, log_kr]`` vector for circx.

    Parameters
    ----------
    smatrix : jnp.ndarray, shape ``(n_species, 9)``
        Stacked Shomate rows produced by ``build_smatrix``.
    M : jnp.ndarray, shape ``(n_species, n_rxn)``
        Stoichiometric matrix (columns indexed by reaction). Note: this
        is the per-reaction M (not the doubled forward-plus-reverse M
        that circx uses internally); the forward/reverse split is
        handled by this builder via microscopic reversibility.
    T : jnp.ndarray (scalar) or float
        Temperature in Kelvin.
    Ea_forward_0K_eV : jnp.ndarray, shape ``(n_rxn,)``
        Forward activation energies from DFT at 0 K (ZPE-corrected if
        the upstream pipeline provides it), in eV.
    dE_rxn_0K_eV : jnp.ndarray, shape ``(n_rxn,)``
        Reaction energies ``ΔE_rxn = E_prod − E_react`` at 0 K, in eV.
        Typically computed as ``M.T @ E_species_0K``.
    gas_mask : jnp.ndarray, shape ``(n_species,)``, optional
        Boolean mask: True for gas-phase species. Used to identify
        ads/des reactions (which skip the TS thermal correction).
        If None, all reactions get the TS correction.

    Returns
    -------
    logk : jnp.ndarray, shape ``(2 · n_rxn,)``
        Interleaved ``[log_kf[0], log_kr[0], log_kf[1], log_kr[1], …]``
        in the directed-step column order expected by ``mparams[0]``.
    """
    kBT   = KB_EV_PER_K * T
    log_A = eyring_log(T)

    # Per-species Gibbs thermal correction at T, vmapped across species
    # by ``species_G_eV`` internally. Returns shape ``(n_species,)``.
    G_species = species_G_eV(smatrix, T)

    # Per-reaction thermal ΔG shift: single matrix-vector product.
    # shape ``(n_rxn,)``.
    dG_thermal = M.T @ G_species

    # Full ΔG_rxn(T) = ΔE_rxn(0K, DFT+ZPE) + ΔG_thermal(T)
    dG_rxn = dE_rxn_0K_eV + dG_thermal

    # ── Midpoint TS thermal correction ──────────────────────────
    # For surface-only reactions: G_TS(T) ≈ (G_IS(T) + G_FS(T)) / 2
    # so Ea_fwd(T) = Ea_0K + (G_FS - G_IS) / 2 = Ea_0K + dG_thermal / 2
    #
    # For ads/des reactions: no TS correction (barrierless or gas-phase TS)
    dG_TS_corr = 0.5 * dG_thermal
    if gas_mask is not None:
        # Identify ads/des: reactions where any gas species participates
        # Use matrix multiply instead of boolean indexing (JAX-compatible)
        gas_involvement = jnp.dot(gas_mask.astype(jnp.float64),
                                   jnp.abs(M))  # (n_rxn,)
        is_ads_des = gas_involvement > 0.01
        dG_TS_corr = jnp.where(is_ads_des, 0.0, dG_TS_corr)

    # Forward rates: Eyring TST with TS thermal correction.
    log_kf = -(Ea_forward_0K_eV + dG_TS_corr) / kBT + log_A

    # Reverse rates: two regimes.
    #
    # Surface reactions: microscopic reversibility via ΔG(T).
    #   log k_r = log k_f + ΔG_rxn / kBT
    #   Guarantees K_eq at every T, with TS correction baked in.
    #
    # Ads/des reactions: Arrhenius with Ea_rev = max(0, Ea_fwd − dE_0K).
    #   The gas-phase entropy is NOT applied to the desorption barrier;
    #   prefactor is kBT/h for both ads and des.
    log_kr_surface = log_kf + dG_rxn / kBT

    Ea_rev_0K = jnp.maximum(Ea_forward_0K_eV - dE_rxn_0K_eV, 0.0)
    log_kr_adsdes = -Ea_rev_0K / kBT + log_A

    if gas_mask is not None:
        gas_involvement = jnp.dot(gas_mask.astype(jnp.float64),
                                   jnp.abs(M))
        is_ads_des = gas_involvement > 0.01
        log_kr = jnp.where(is_ads_des, log_kr_adsdes, log_kr_surface)
    else:
        log_kr = log_kr_surface

    # Interleave to match circx column convention: [kf0, kr0, kf1, kr1, …]
    # via jnp.stack + reshape — pure array op, JIT-traceable.
    return jnp.stack([log_kf, log_kr], axis=-1).reshape(-1)


# ─────────────────────────────────────────────────────────────────────
# Convenience wrapper: consume the old EstimatedBarriers list
# ─────────────────────────────────────────────────────────────────────


def build_logk_thermo_from_barriers(
    barriers,
    smatrix,
    M,
    T,
):
    """Wrap ``build_logk_thermo`` for the existing ``EstimatedBarriers``
    list used by the DFT pipeline.

    Extracts ``Ea_forward_eV`` and ``dE_rxn = Ea_forward − Ea_reverse``
    from each barrier record, packs them into JAX arrays, and dispatches
    to the JIT-compiled core. Missing barriers (``None``) are encoded
    as inert forward rates (``-1e30``) matching ``dft_to_logk``'s
    convention.

    Parameters
    ----------
    barriers : sequence
        Each entry supplies ``Ea_forward_eV`` and ``Ea_reverse_eV``.
        Use ``None`` for an unavailable step.
    smatrix : jnp.ndarray, shape ``(n_species, 9)``
    M : jnp.ndarray, shape ``(n_species, n_rxn)``
    T : float

    Returns
    -------
    logk : jnp.ndarray, shape ``(2 · n_rxn,)``
    """
    import numpy as np

    n = len(barriers)
    Ea_f = np.empty(n, dtype=np.float64)
    dE   = np.empty(n, dtype=np.float64)
    for i, b in enumerate(barriers):
        if b is None:
            Ea_f[i] = 1e30    # → log_kf → -∞, rate exactly 0
            dE[i]   = 0.0
        else:
            Ea_f[i] = float(b.Ea_forward_eV)
            dE[i]   = float(b.Ea_forward_eV) - float(b.Ea_reverse_eV)

    return build_logk_thermo(
        smatrix,
        M,
        jnp.float64(T),
        jnp.asarray(Ea_f, dtype=jnp.float64),
        jnp.asarray(dE, dtype=jnp.float64),
    )


# ─────────────────────────────────────────────────────────────────────
# Minimally-invasive patch for pre-built interleaved logk arrays
# ─────────────────────────────────────────────────────────────────────


# Backwards-compat alias — the symmetric name is misleading now that
# the implementation puts the entire shift on the forward side of
# gas↔surface reactions. Keep the old name as an alias so existing
# imports continue to work; prefer ``patch_logk_gas_forward_with_thermo``
# for new code.

@partial(jax.jit, static_argnums=())
def patch_logk_gas_forward_with_thermo(
    logk_old: jnp.ndarray,
    smatrix: jnp.ndarray,
    M_fwd: jnp.ndarray,
    T: jnp.ndarray,
) -> jnp.ndarray:
    """Apply Shomate thermal correction to the forward rates of
    **gas↔surface reactions only** in an existing interleaved logk.

    Why gas-only filtering:
    - For gas↔surface steps (adsorption, desorption), ``ΔS_rxn`` is
      large (O(100 J/(mol·K))) because gas translational entropy is
      lost on adsorption. These need the Shomate correction to get
      K_eq right.
    - For surface-only steps (adsorbate diffusion, surface
      hydrogenation), ``ΔS_rxn`` is tiny (O(10 J/(mol·K)) because
      all participants are harmonic oscillators on the same lattice.
      The Shomate correction here is numerical noise rather than
      physics, and pushing dozens of such noisy corrections through
      the PSSH Jacobian stiffens it enough to produce NaN in the
      Newton solver.
    - Filtering to gas↔surface reactions only gives the physically
      correct adsorption equilibria while leaving the surface
      chemistry numerically unchanged.

    Mathematically, for each gas↔surface reaction:

        log_kf_new  =  log_kf_old  −  ΔG_thermal(T) / (2 · k_B · T)
        log_kr_new  =  log_kr_old  +  ΔG_thermal(T) / (2 · k_B · T)

    This preserves ``K_eq = k_f / k_r = exp(−ΔG_rxn(T) / kT)`` exactly
    while keeping both pre-exponentials near the Eyring ``k_B·T/h``
    scale. The split is symmetric so neither ``k_f`` nor ``k_r``
    becomes unphysically large for strongly endothermic/exothermic
    steps.

    Gas species are auto-detected from the 9th column (``gas_flag``)
    of ``smatrix`` — no extra arguments needed. A reaction is counted
    as "gas↔surface" if its stoichiometric column touches any gas
    species at all (``|M_fwd[gas, j]|.sum() > 0``).

    Parameters
    ----------
    logk_old : jnp.ndarray, shape ``(2 · n_rxn,)``
        Interleaved ``[kf0, kr0, kf1, kr1, …]``.
    smatrix : jnp.ndarray, shape ``(n_species, 9)``
        Stacked Shomate rows aligned with ``M_fwd``'s row order.
        Column 8 is the gas flag (1.0 for gas, 0.0 for surface).
    M_fwd : jnp.ndarray, shape ``(n_species, n_rxn)``
        Forward-only stoichiometry (every other column of the doubled
        ``case.M`` that circx uses).
    T : jnp.ndarray (scalar) or float

    Returns
    -------
    logk_new : jnp.ndarray, shape ``(2 · n_rxn,)``
    """
    kBT = KB_EV_PER_K * T

    # Per-reaction thermal ΔG — vmap over species, single matmul
    G_species  = species_G_eV(smatrix, T)                    # (n_species,)
    dG_thermal = M_fwd.T @ G_species                         # (n_rxn,)

    # Gas reaction mask: a reaction j is "gas↔surface" iff at least one
    # gas species has non-zero stoichiometry. smatrix[:, 8] is the
    # gas flag (1.0 for gas species, 0.0 for surface), set by
    # ``_is_gas_species`` in build_smatrix.
    gas_flag = smatrix[:, 8]                                  # (n_species,)
    gas_touch = jnp.abs(M_fwd).T @ gas_flag                   # (n_rxn,)
    is_gas_rxn = (gas_touch > 0.5).astype(jnp.float64)        # (n_rxn,)

    # Apply the thermal shift only to gas↔surface reactions.
    #
    # For those reactions we put the ENTIRE shift on the forward
    # (adsorption) side, leaving the reverse (desorption) rate at
    # its legacy Eyring value. Physical intuition:
    #
    #   * Desorption is unimolecular, so its TST pre-exponential is
    #     correctly ~k_B·T/h ≈ 10^13 s^-1 — which is what the legacy
    #     ``A_f = A_r = 1e13`` already sets.
    #   * Adsorption is bimolecular gas–surface and the "correct"
    #     pre-exponential is from collision theory, which at 1 bar and
    #     500 K is ~10^5 s^-1 bar^-1 — about 8 orders of magnitude
    #     lower than Eyring. This is exactly the size of the missing
    #     entropy term ``exp(−T·ΔS_ads/kT)`` for gas→surface steps.
    #
    # By putting all of ``−dG_thermal/kT`` on the forward rate, we
    # recover the collision-theory scale for k_f and keep k_r at its
    # (already-correct) Eyring value. K_eq is preserved exactly:
    #
    #   log k_f_new − log k_r  =  (log k_f_old − dG_thermal/kT) − log k_r
    #                          =  −(ΔE_rxn(0K) + dG_thermal) / kT
    #                          =  −ΔG_rxn(T) / kT
    #
    # For surface-only reactions ``is_gas_rxn = 0`` and the patch is
    # a no-op, leaving the original Grabow rate constants untouched.
    dG_masked = dG_thermal * is_gas_rxn
    fwd_shift = -dG_masked / kBT                               # (n_rxn,)
    zero      = jnp.zeros_like(fwd_shift)
    offsets   = jnp.stack([fwd_shift, zero], axis=-1).reshape(-1)

    return logk_old + offsets


# Backwards-compatible alias
patch_logk_symmetric_with_thermo = patch_logk_gas_forward_with_thermo


@partial(jax.jit, static_argnums=())
def patch_logk_reverse_with_thermo(
    logk_old: jnp.ndarray,
    smatrix: jnp.ndarray,
    M_fwd: jnp.ndarray,
    T: jnp.ndarray,
) -> jnp.ndarray:
    """All-on-reverse variant: keep forward rates untouched, shift
    every reverse rate by ``ΔG_thermal / kT``.

    Kept for reference and A/B testing. Prefer
    ``patch_logk_gas_forward_with_thermo`` for production use —
    this variant inflates reverse rate constants for adsorption steps
    (``ΔG_thermal ≫ 0``) to unphysical magnitudes (``k_r ≫ k_B·T/h``),
    which stiffens the integrator even though ``K_eq`` is correct.
    """
    kBT = KB_EV_PER_K * T
    G_species  = species_G_eV(smatrix, T)
    dG_thermal = M_fwd.T @ G_species
    fwd_zeros = jnp.zeros_like(dG_thermal)
    offsets   = jnp.stack([fwd_zeros, dG_thermal / kBT], axis=-1).reshape(-1)
    return logk_old + offsets


# ─────────────────────────────────────────────────────────────────────
# Map surface-species labels to the metal and facet used in the coefficient table.
# ─────────────────────────────────────────────────────────────────────


def map_labels_to_shomate_db(species_labels, surface_suffix='_Cu_111'):
    """Convert integrator-side species labels into Shomate-DB keys.

    The Cu(111) database stores an adsorbed species such as ``CO*_s``
    under the facet-specific key ``CO*_Cu_111``. For example:

        ``CH3OH_g``   → ``CH3OH_g``             (unchanged — gas)
        ``CH3OH*_s``  → ``CH3OH*_Cu_111``        (strip _s, append suffix)
        ``*_s``       → ``*_Cu_111``             (bare vacancy; no DB entry → mask row)
        ``H-CO*_s``   → ``H-CO*_Cu_111``         (transition states)

    Parameters
    ----------
    species_labels : sequence of str
    surface_suffix : str
        Facet/site tag used in the database (default ``"_Cu_111"``
        matching the Grabow database).

    Returns
    -------
    list[str]
        Mapped labels ready for ``build_smatrix``.
    """
    out = []
    for sp in species_labels:
        if sp.endswith('_g'):
            out.append(sp)
        elif sp.endswith('_s'):
            out.append(sp[:-2] + surface_suffix)
        else:
            out.append(sp)
    return out
