"""Evaluate Shomate enthalpy, entropy and heat capacity with JAX.

Data layout
-----------
Each species is represented by a 9-element coefficient row:

    svec = [A, B, C, D, E, F, G, H_ref, gas_flag]

The first 8 entries are the standard Shomate coefficients (NIST webbook
convention); the last entry is a 0/1 flag that activates the gas-phase
reference correction inside ``_shomate_eq``.

Stacking all species into an ``(n_species, 9)`` matrix allows the whole
model to evaluate with a single ``vmap`` call plus matrix-vector
products, which is what the integrator pipeline needs for
``jax.jit`` / ``jax.grad``.
"""

import json
import numpy as np
import jax.numpy as jnp
from jax import vmap

# kJ/mol → eV
KJ_PER_MOL_TO_EV = 0.01036427

# Default Shomate reference temperature (K) — the T at which
# H°(T) − H°(298.15) = 0 by construction.
TEMPERATURE_REF = 298.15


# ─────────────────────────────────────────────────────────────────────
# Single-species temperature basis and reference-state corrections
# ─────────────────────────────────────────────────────────────────────


def _tmatrix(t):
    """Build the [H, S, Cp] temperature basis vectors at t = T/1000.

    The three basis vectors dot into the Shomate coefficient vector to
    yield H, S, Cp respectively:

        H/1 kJ/mol       = svec[:-1] · th
        S/(J/(mol·K))    = svec[:-1] · ts
        Cp/(J/(mol·K))   = svec[:-1] · tcp
    """
    th  = jnp.array([t, (t**2)/2., (t**3)/3., (t**4)/4., -1./t, 1., 0., -1.])
    ts  = jnp.array([jnp.log(t), t, (t**2)/2., (t**3)/3., -1./(2.*t**2), 0., 1., 0.])
    tcp = jnp.array([1., t, t**2, t**3, jnp.reciprocal(t**2), 0., 0., 0.])
    return th, ts, tcp


def _shomate_eq(svec, temperature):
    """Evaluate (dH, dS, Cp_T) at temperature for one species.

    Parameters
    ----------
    svec : jnp.ndarray, shape (9,)
        Shomate row ``[A, B, C, D, E, F, G, H_ref, gas_flag]``.
    temperature : float (scalar)
        Temperature in Kelvin.

    Returns
    -------
    dH : jnp.ndarray (scalar)
        Enthalpy correction (H(T) − H(298.15)) in eV. For gas-flagged
        species the reference-state offset is applied so that the gas
        and adsorbate tables are on a consistent DFT/NIST baseline.
    dS : jnp.ndarray (scalar)
        Absolute standard entropy S°(T) in eV/K.
    Cp_T : jnp.ndarray (scalar)
        Heat capacity Cp°(T) in J/(mol·K) at the requested temperature,
        retained for post-processing (not used in the logk assembly).
    """
    tref = TEMPERATURE_REF / 1000.
    t = temperature / 1000.

    th, ts, tcp = _tmatrix(t)
    thref, _, tcpref = _tmatrix(tref)

    dS     = svec[:-1].dot(ts / 1e3)                                  # kJ/(mol·K)
    Cp_T   = svec[:-1].dot(tcp)                                       # J/(mol·K) at T
    dH     = svec[:-1].dot(th + svec[-1] * (-thref + tcpref * tref / 1e3))  # kJ/mol

    return dH * KJ_PER_MOL_TO_EV, dS * KJ_PER_MOL_TO_EV, Cp_T


# ─────────────────────────────────────────────────────────────────────
# Vectorized evaluator — batched over species, scalar temperature
# ─────────────────────────────────────────────────────────────────────


# ``shomate_eq_vmap(smatrix, T) → (dH, dS, Cp_T)``. Each output is
# a vector of length n_species. This is the primary workhorse used by
# the consistency module; downstream code should call this (or one of
# the ``species_*_eV`` convenience wrappers below), not the per-species
# ``_shomate_eq``.
shomate_eq_vmap = vmap(_shomate_eq, in_axes=(0, None))


def species_H_and_S_eV(smatrix, T):
    """Per-species (dH, dS) at temperature T in eV and eV/K.

    Parameters
    ----------
    smatrix : jnp.ndarray, shape (n_species, 9)
        Stacked Shomate rows.
    T : float
        Temperature in Kelvin.

    Returns
    -------
    (dH, dS) : tuple of jnp.ndarray, each shape (n_species,)
    """
    dH, dS, _ = shomate_eq_vmap(smatrix, jnp.float64(T))
    return dH, dS


def species_G_eV(smatrix, T):
    """Per-species Gibbs-free-energy thermal correction G(T) in eV.

    ``G(T) = (H(T) − H(298.15)) − T · S°(T)``, with the gas-phase
    reference correction already folded in via the gas flag.
    """
    dH, dS = species_H_and_S_eV(smatrix, T)
    return dH - T * dS


# ─────────────────────────────────────────────────────────────────────
# Backwards-compatible per-species wrappers (kJ/mol units)
# ─────────────────────────────────────────────────────────────────────


def shomate_H(T, coeffs):
    """Single-species enthalpy H(T) − H(298.15) in kJ/mol.

    Accepts an 8- or 9-element coefficient list. When the 9-element
    form is provided, the gas-flag correction is applied.
    """
    c = jnp.asarray(coeffs)
    if c.shape[-1] == 8:
        c = jnp.concatenate([c, jnp.zeros(1)])  # treat as adsorbate
    dH_eV, _, _ = _shomate_eq(c, jnp.float64(T))
    return dH_eV / KJ_PER_MOL_TO_EV


def shomate_S(T, coeffs):
    """Single-species absolute entropy S°(T) in J/(mol·K)."""
    c = jnp.asarray(coeffs)
    if c.shape[-1] == 8:
        c = jnp.concatenate([c, jnp.zeros(1)])
    _, dS_eV_per_K, _ = _shomate_eq(c, jnp.float64(T))
    return dS_eV_per_K / KJ_PER_MOL_TO_EV * 1e3  # eV/K → J/(mol·K)


def shomate_G(T, coeffs):
    """Single-species G(T) − H(298.15) in kJ/mol."""
    return shomate_H(T, coeffs) - T * shomate_S(T, coeffs) / 1e3


def shomate_Cp(T, coeffs):
    """Single-species heat capacity Cp°(T) in J/(mol·K)."""
    c = jnp.asarray(coeffs)
    if c.shape[-1] == 8:
        c = jnp.concatenate([c, jnp.zeros(1)])
    _, _, Cp_ref = _shomate_eq(c, jnp.float64(T))
    return Cp_ref


# ─────────────────────────────────────────────────────────────────────
# Database loader + smatrix builder
# ─────────────────────────────────────────────────────────────────────


def load_shomate_db(path):
    """Load a Shomate coefficient database from JSON.

    Returns
    -------
    dict[str, list[float]]
        Mapping species label → 8-element coefficient list
        ``[A, B, C, D, E, F, G, H_ref]``. The gas flag is added at
        ``build_smatrix`` time based on the species label suffix.
    """
    with open(path) as f:
        raw = json.load(f)
    db = {}
    for sp, data in raw.items():
        db[sp] = [data[k] for k in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']]
    return db


def _is_gas_species(label):
    """Return True if the species label denotes a gas-phase species.

    Convention: labels ending in ``_g`` are gas, everything else
    (adsorbates, transition states, bare sites) is treated as surface.
    """
    return label.endswith('_g')


def _cross_metal_fallbacks(sp):
    """Generate fallback labels for species missing from the database.

    Adsorbate thermodynamics in the harmonic approximation are only
    weakly metal-dependent — the vibrational frequencies on Ag(111)
    and Cu(111) for the same adsorbate differ by a few percent, which
    changes S°(T) by ~5 J/(mol·K). That's smaller than the DFT
    uncertainty in formation energies. For species on metals where
    we don't have explicit Shomate data, fall back to the Cu(111)
    analog.

    Ordering matters: the first matching entry in the database wins.
    """
    fallbacks = []
    # _Ag_111 → _Cu_111 (use Cu analog for Ag adsorbates)
    if '_Ag_111' in sp:
        fallbacks.append(sp.replace('_Ag_111', '_Cu_111'))
    # Remove underscore-separated co-adsorbate prefix (e.g.
    # ``C2H4_O*_Ag_111`` falls back to ``O*_Cu_111`` on the principle
    # that the O* contribution dominates the thermal correction).
    # This keeps the gas↔surface entropy picture honest even when the
    # exact coadsorbate complex has no tabulated entry.
    if '_Ag_111' in sp and '*' in sp:
        base = sp.split('*')[0]  # e.g. "C2H4_O" from "C2H4_O*_Ag_111"
        if '_' in base:
            # Try the trailing token (e.g. "O" → "O*_Cu_111")
            tail = base.rsplit('_', 1)[-1]
            fallbacks.append(f'{tail}*_Cu_111')
    return fallbacks


def build_smatrix(db, species_labels, *, verbose=False):
    """Stack per-species Shomate rows into an (n_species, 9) matrix.

    Parameters
    ----------
    db : dict[str, list[float]]
        Output of ``load_shomate_db``.
    species_labels : sequence of str
        Species present in the mechanism (order defines row order).
    verbose : bool, default False
        If True, print a one-line notice for each species that fell
        back to a cross-metal analog or was missed entirely.

    Returns
    -------
    smatrix : np.ndarray, shape (n_species, 9)
        Row ``i`` is ``[A, B, C, D, E, F, G, H_ref, gas_flag]`` for
        ``species_labels[i]``. Species not found in the database (even
        after fallback) get a row of zeros (zero thermal correction).
    mask : np.ndarray, shape (n_species,)
        1.0 for species found directly, 0.5 for fallback hits,
        0.0 for misses. Useful for diagnostics.
    """
    n = len(species_labels)
    smatrix = np.zeros((n, 9), dtype=np.float64)
    mask = np.zeros(n, dtype=np.float64)
    for i, sp in enumerate(species_labels):
        if sp in db:
            smatrix[i, :8] = db[sp]
            smatrix[i, 8]  = 1.0 if _is_gas_species(sp) else 0.0
            mask[i] = 1.0
            continue
        # Try cross-metal fallbacks
        hit = None
        for alt in _cross_metal_fallbacks(sp):
            if alt in db:
                hit = alt
                break
        if hit is not None:
            smatrix[i, :8] = db[hit]
            smatrix[i, 8]  = 1.0 if _is_gas_species(sp) else 0.0
            mask[i] = 0.5
            if verbose:
                print(f'  [smatrix] {sp} → {hit} (cross-metal fallback)')
        elif verbose and sp != '*_Cu_111' and sp != '*_Ag_111':
            print(f'  [smatrix] {sp}: no Shomate data, zero thermal correction')
    return smatrix, mask
