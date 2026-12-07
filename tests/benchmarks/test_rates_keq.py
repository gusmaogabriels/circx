"""Rate constants + thermodynamic consistency (id=rates-keq).

Two independent claims are gated here, each against an INDEPENDENT ORACLE
(never a snapshot):

  1.  Rate-constant CONSTRUCTION reproduces the textbook forms.
        * ``circx.mkm.shomate_rates.compute_logk_shomate`` builds Eyring/TST
          rate constants  k = (k_B T/h) · exp(dS/R) · exp(-dH/RT).  For a
          non-activated step with zero entropy/thermal correction this
          collapses to the pure Arrhenius form  k = A · exp(-Ea/RT)  with the
          universal Eyring prefactor  A = k_B T/h.  Reference =
          ``analytical.arrhenius`` / ``analytical.eyring_tst`` (EXACT closed
          forms).
        * ``circx.thermo.consistency.build_logk_thermo`` builds the forward
          rate  k_f = (k_B T/h) · exp(-Ea/kT)  in the eV unit system.  Same
          Arrhenius/Eyring closed form; oracle via ``mpmath``.

  2.  MICROSCOPIC REVERSIBILITY:  ``build_logk_thermo`` derives the reverse
      rate so that  k_f / k_r = K_eq(T) = exp(-ΔG_rxn(T)/kT)  by construction.
      We build a reaction with a KNOWN ΔG and check the reverse constant
      against an arbitrary-precision ``mpmath`` evaluation of the exponential.

Physical constants used by each circx module are read FROM THAT MODULE'S
SOURCE (shomate_rates: R=8.314, kB=1.380649e-23, h=6.62607e-34;
consistency: KB_EV_PER_K=8.617333262e-5, H_EV_S=4.135667696e-15), never from
memory — the gates below verify the algebraic FORM, not a constant choice.
"""
import numpy as np
import pytest

import jax.numpy as jnp

from tests.benchmarks import vandv
from tests.benchmarks.data import analytical


# Constants exactly as coded in circx.mkm.shomate_rates (read from source).
_SR_KB = 1.380649e-23      # J/K
_SR_H = 6.62607e-34        # J*s  (note: truncated CODATA in that module)
_SR_R = 8.314              # J/(mol*K)
_EV_TO_JMOL = 96485.0      # eV -> J/mol as used in shomate_rates


def _kBT_h_shomate(T):
    """Eyring universal prefactor with shomate_rates' own constants."""
    return _SR_KB * T / _SR_H


# ---------------------------------------------------------------------------
# 1a. shomate_rates: Eyring universal prefactor  k_B T / h
# ---------------------------------------------------------------------------
@pytest.mark.verification
@pytest.mark.parametrize("T", [300.0, 500.0, 750.0, 1000.0])
def test_shomate_eyring_prefactor(T):
    """A non-activated step with Ea=0, dE=0 has zero barrier and zero entropy
    correction, so k_f = k_r = k_B T/h exactly (the Eyring TST prefactor).

    Reference: analytical.eyring_tst(T, dG_act=0) = k_B T/h (EXACT closed form).
    """
    from circx.mkm.shomate_rates import compute_logk_shomate
    rxn = [{"reactants": ["X"], "products": ["Y"],
            "omega": 1.0, "ts_name": None, "Ea": 0.0, "dE": 0.0}]
    logk = compute_logk_shomate(rxn, {}, T)
    kf, kr = float(np.exp(logk[0])), float(np.exp(logk[1]))
    ref = float(analytical.eyring_tst(T, 0.0))   # k_B T / h
    # rtol 1e-6 absorbs the ~2e-8 difference from the truncated h in shomate.
    vandv.assert_close(kf, ref, rtol=1e-6, what=f"shomate k_f prefactor (T={T})")
    vandv.assert_close(kr, ref, rtol=1e-6, what=f"shomate k_r prefactor (T={T})")


# ---------------------------------------------------------------------------
# 1b. shomate_rates: full Arrhenius form  k = A exp(-Ea/RT)
# ---------------------------------------------------------------------------
@pytest.mark.verification
@pytest.mark.parametrize("T", [350.0, 523.0, 700.0])
def test_shomate_arrhenius_form(T):
    """Non-activated step (ts_name=None) => no entropy / thermal TS correction,
    so both directions are pure Arrhenius:
        k_f = (k_B T/h) exp(-Ea_f/RT),  Ea_f = 0.5 eV
        k_r = (k_B T/h) exp(-Ea_r/RT),  Ea_r = max(Ea-dE,0) = 0.7 eV
    Reference: analytical.arrhenius with A = k_B T/h and circx's own R (EXACT).
    """
    from circx.mkm.shomate_rates import compute_logk_shomate
    Ea, dE = 0.5, -0.2
    rxn = [{"reactants": ["X"], "products": ["Y"],
            "omega": 1.0, "ts_name": None, "Ea": Ea, "dE": dE}]
    logk = compute_logk_shomate(rxn, {}, T)
    kf, kr = float(np.exp(logk[0])), float(np.exp(logk[1]))

    A = _kBT_h_shomate(T)
    kf_ref = float(analytical.arrhenius(A, Ea * _EV_TO_JMOL, T, R=_SR_R))
    Ea_r = max(Ea - dE, 0.0)                       # 0.7 eV
    kr_ref = float(analytical.arrhenius(A, Ea_r * _EV_TO_JMOL, T, R=_SR_R))

    vandv.assert_close(kf, kf_ref, rtol=1e-9, what=f"shomate k_f Arrhenius (T={T})")
    vandv.assert_close(kr, kr_ref, rtol=1e-9, what=f"shomate k_r Arrhenius (T={T})")


@pytest.mark.metamorphic
def test_shomate_arrhenius_slope_recovers_barrier():
    """Constant-free FORM check: ln k_f vs 1/T is a straight line of slope
    -Ea/R.  Recovering the slope must return the input barrier (using the R
    that shomate_rates itself uses), independent of any prefactor constant.
    """
    from circx.mkm.shomate_rates import compute_logk_shomate
    Ea = 0.8                                        # eV
    Ts = np.array([300.0, 400.0, 500.0, 600.0, 800.0])
    lnkf = []
    for T in Ts:
        rxn = [{"reactants": ["X"], "products": ["Y"],
                "omega": 1.0, "ts_name": None, "Ea": Ea, "dE": 0.0}]
        logk = compute_logk_shomate(rxn, {}, T)
        # remove the (weakly T-dependent) ln(k_B T/h) prefactor so the residual
        # is a pure Arrhenius exponent -Ea/(R T).
        lnkf.append(float(logk[0]) - np.log(_kBT_h_shomate(T)))
    slope = np.polyfit(1.0 / Ts, np.asarray(lnkf), 1)[0]      # = -Ea_Jmol/R
    Ea_recovered = -slope * _SR_R / _EV_TO_JMOL               # back to eV
    vandv.assert_close(Ea_recovered, Ea, rtol=1e-10,
                       what="Arrhenius slope recovers Ea (eV)")


# ---------------------------------------------------------------------------
# 1c. consistency.build_logk_thermo: Eyring/Arrhenius forward rate (eV units)
# ---------------------------------------------------------------------------
def _build_logk(smatrix, M, T, Ea, dE, gas_mask=None):
    from circx.thermo import consistency as C
    return np.asarray(C.build_logk_thermo(
        jnp.asarray(smatrix, dtype=jnp.float64),
        jnp.asarray(M, dtype=jnp.float64),
        jnp.float64(T),
        jnp.asarray(Ea, dtype=jnp.float64),
        jnp.asarray(dE, dtype=jnp.float64),
        gas_mask=None if gas_mask is None else jnp.asarray(gas_mask, dtype=jnp.float64),
    ))


@pytest.mark.oracle
@pytest.mark.skipif(not vandv.mp_available(), reason="mpmath not installed")
@pytest.mark.parametrize("T", [400.0, 523.0, 650.0])
def test_consistency_forward_eyring_mpmath(T):
    """With a zero Shomate matrix the thermal correction vanishes, so
        log k_f = -Ea/(k_B T) + log(k_B T/h)   (Eyring/TST, eV units).
    Oracle: mpmath evaluation of the same closed form with consistency's own
    eV-system constants (KB_EV_PER_K, H_EV_S).
    """
    import mpmath as mp
    from circx.thermo import consistency as C
    mp.mp.dps = 40

    Ea_eV = 0.65
    smat = np.zeros((3, 9))
    M = np.array([[-1.0], [1.0], [0.0]])            # A -> B, surface-only
    logk = _build_logk(smat, M, T, [Ea_eV], [-0.30], gas_mask=None)

    kBT = mp.mpf(C.KB_EV_PER_K) * mp.mpf(T)
    logA = mp.log(mp.mpf(C.KB_EV_PER_K) * mp.mpf(T) / mp.mpf(C.H_EV_S))
    log_kf_ref = float(-mp.mpf(Ea_eV) / kBT + logA)
    vandv.assert_close(float(logk[0]), log_kf_ref, rtol=1e-12, atol=1e-10,
                       what=f"consistency log k_f Eyring (T={T})")


# ---------------------------------------------------------------------------
# 2. MICROSCOPIC REVERSIBILITY:  k_r = k_f / K_eq,  K_eq = exp(-ΔG/kT)
# ---------------------------------------------------------------------------
@pytest.mark.oracle
@pytest.mark.literature
@pytest.mark.skipif(not vandv.mp_available(), reason="mpmath not installed")
@pytest.mark.parametrize("T", [400.0, 523.0, 700.0])
@pytest.mark.parametrize("dE_eV", [-0.50, -0.10, 0.10, 0.42])
def test_microscopic_reversibility(T, dE_eV):
    """Construct a surface reaction with a KNOWN ΔG (zero Shomate matrix =>
    ΔG_rxn(T) = ΔE_rxn(0K) = dE_eV) and verify the reverse constant satisfies
        k_f / k_r = K_eq(T) = exp(-ΔG/(k_B T)).
    Oracle: mpmath exponential (arbitrary precision) of the KNOWN ΔG.
    This is the core microscopic-reversibility gate of consistency.py.
    """
    import mpmath as mp
    from circx.thermo import consistency as C
    mp.mp.dps = 40

    smat = np.zeros((3, 9))
    M = np.array([[-1.0], [1.0], [0.0]])
    logk = _build_logk(smat, M, T, [0.7], [dE_eV], gas_mask=None)

    ratio = float(np.exp(logk[0] - logk[1]))        # k_f / k_r
    Keq_ref = float(mp.e ** (-mp.mpf(dE_eV) / (mp.mpf(C.KB_EV_PER_K) * mp.mpf(T))))
    vandv.assert_close(ratio, Keq_ref, rtol=1e-11,
                       what=f"k_f/k_r = K_eq (T={T}, dE={dE_eV})")


@pytest.mark.metamorphic
def test_keq_independent_of_forward_barrier():
    """Metamorphic: K_eq is a state function — changing the forward barrier Ea
    must move k_f and k_r together, leaving k_f/k_r (=K_eq) invariant.
    No external oracle needed.
    """
    T, dE = 523.0, -0.25
    smat = np.zeros((3, 9))
    M = np.array([[-1.0], [1.0], [0.0]])
    ratios = []
    for Ea in [0.2, 0.6, 1.0, 1.5]:
        logk = _build_logk(smat, M, T, [Ea], [dE], gas_mask=None)
        ratios.append(float(np.exp(logk[0] - logk[1])))
    r0 = ratios[0]
    for r in ratios[1:]:
        vandv.assert_close(r, r0, rtol=1e-12,
                           what="K_eq invariant under forward-barrier change")


@pytest.mark.metamorphic
@pytest.mark.parametrize("dE_eV,expect_gt", [(-0.4, True), (-0.05, True),
                                             (0.05, False), (0.4, False)])
def test_keq_direction_sign(dE_eV, expect_gt):
    """Metamorphic: an exothermic step (ΔG<0) is product-favored (K_eq>1 =>
    k_f>k_r); an endothermic step (ΔG>0) is reactant-favored (k_f<k_r)."""
    T = 500.0
    smat = np.zeros((3, 9))
    M = np.array([[-1.0], [1.0], [0.0]])
    logk = _build_logk(smat, M, T, [0.8], [dE_eV], gas_mask=None)
    kf_gt_kr = float(logk[0]) > float(logk[1])
    assert kf_gt_kr == expect_gt, (
        f"dE={dE_eV}: expected k_f>k_r={expect_gt}, got k_f>k_r={kf_gt_kr}")


@pytest.mark.metamorphic
def test_microscopic_reversibility_with_thermal_correction():
    """With a NON-zero Shomate matrix the TS thermal split enters k_f, but the
    builder must still satisfy k_f/k_r = exp(-ΔG_rxn(T)/kT) with
    ΔG_rxn = ΔE(0K) + M^T·G(T).  We verify this identity using circx's own
    Gibbs correction species_G_eV — a structural (metamorphic) self-consistency
    check that microscopic reversibility survives the thermal correction.
    """
    from circx.thermo import consistency as C
    from circx.thermo.shomate import species_G_eV
    T = 523.0
    # A small but non-trivial surface Shomate matrix (gas_flag column = 0).
    rng = np.random.default_rng(0)
    smat = np.zeros((3, 9))
    smat[:, :8] = rng.normal(scale=5.0, size=(3, 8))
    M = np.array([[-1.0], [1.0], [-1.0]])          # 2 reactants -> 1 product-ish
    dE = np.array([-0.15])
    logk = _build_logk(smat, M, T, [0.9], dE, gas_mask=None)

    G = np.asarray(species_G_eV(jnp.asarray(smat), jnp.float64(T)))
    dG_rxn = float(dE[0] + M[:, 0] @ G)
    kBT = C.KB_EV_PER_K * T
    ratio = float(np.exp(logk[0] - logk[1]))
    vandv.assert_close(ratio, float(np.exp(-dG_rxn / kBT)), rtol=1e-10,
                       what="k_f/k_r = exp(-dG_rxn/kT) with thermal correction")
