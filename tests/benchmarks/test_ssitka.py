"""V&V gate for the SSITKA isotope-transient operator (cstr_solver.ssitka_response).

Steady-State Isotopic Transient Kinetic Analysis extracts surface residence
times from the decay of an isotopic label after a step switch of the feed
isotope, at chemical steady state.

Reference
---------
J.M. Shannon, J.G. Goodwin Jr., "Characterization of Catalytic Surfaces by
Isotopic-Transient Kinetics during Steady-State Reaction", Chem. Rev. 95 (1995)
677-695.  Key SSITKA identity: the mean surface residence time of a labelled
intermediate is  tau = N / F  (surface inventory / turnover flux), and for a
single surface pool drained by a first-order step of rate constant k it equals
1/k -- the reciprocal of the draining eigenvalue.

Minimal mechanism (analytic oracle)
-----------------------------------
    R1:  A_g + *  -> A*      (k1)
    R2:  A*       -> B_g + * (k2)

At steady state r1 = r2 = F and N_{A*} = theta_{A*}, so the labelled fraction of
A* obeys the exact tracer balance

    theta_{A*} d f_{A*}/dt = F (f_{A_g} - f_{A*}),

whose surface eigenvalue is  -F/theta_{A*} = -k2  (tau = 1/k2, INDEPENDENT of
the coverages).  The previous operator R = M @ (dr/dx)^T returned time constants
{10.42 s, 0.576 s} and MISSED the exact eigenvalue -k2 -- this gate locks it in.

This is the isotope operator, not the concentration Jacobian: the label must be
transported through the *reaction fluxes*, and the empty site '*' (which carries
no tracer atom) must not couple into the balance.
"""

import os
import sys

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from circx.mkm.pssh import pssh
from circx.mkm.reactors.cstr_solver import ssitka_response

from tests.benchmarks import vandv


# ---------------------------------------------------------------------------
# Minimal mechanism builder + its steady state
# ---------------------------------------------------------------------------
K1 = 1.0
K2 = 0.5  # -> exact surface eigenvalue -0.5, residence time tau = 1/k2 = 2.0 s


def _build_minimal():
    """A_g + * -> A*, A* -> B_g + * as a circx pssh model."""
    sps = ["A_g", "B_g", "*_s", "A*_s"]
    # rows [A, B, *, A*]; interleaved directional columns [R1f, R1r, R2f, R2r]
    M = np.array(
        [
            [-1, 1, 0, 0],   # A
            [0, 0, 1, -1],   # B
            [-1, 1, 1, -1],  # *
            [1, -1, -1, 1],  # A*
        ],
        dtype=float,
    )
    mkm = pssh(jnp.array(M), sps, fnormalized=False)
    # reverse rate constants ~ 0 (irreversible mechanism)
    mparams = [jnp.log(jnp.array([K1, 1e-30, K2, 1e-30]))]
    return mkm, mparams


def _steady_state():
    """Exact PSSH steady state of the minimal mechanism.

    PSSH on A*:  k1 * x_A * theta_* = k2 * theta_{A*}.  Choose an equal-site
    split theta_* = theta_{A*} = 0.5 and set the gas mole fraction of A so the
    two fluxes balance:  x_A = k2 theta_{A*} / (k1 theta_*) = 0.5.
    """
    theta = jnp.array([0.5, 0.5])           # [theta_*, theta_{A*}]
    C_g = jnp.array([0.5, 0.5])             # [A_g, B_g]  -> x_A = 0.5 at P=1 bar
    return theta, C_g


def _oracle_surface_eigenvalue():
    """Independent oracle: analytic draining eigenvalue of the A* tracer pool."""
    return -K2


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------
@pytest.mark.literature
def test_ssitka_recovers_analytic_residence_time():
    """Operator must contain the exact eigenvalue -k2 (tau = N/F = 1/k2 = 2 s).

    Shannon & Goodwin, Chem. Rev. 95 (1995) 677.  The stale M @ (dr/dx)^T
    operator returned {10.42 s, 0.576 s} and did NOT contain -k2 at all.
    """
    mkm, mparams = _build_minimal()
    theta, C_g = _steady_state()

    out = ssitka_response(mkm, mparams, theta, C_g, T=500.0, P=1e5,
                          tau=0.02, tracer_element="A")

    eig = np.array(out["eigenvalues"]).real
    lam_exact = _oracle_surface_eigenvalue()          # -0.5

    # exact eigenvalue is present
    assert np.min(np.abs(eig - lam_exact)) < 1e-9, (
        f"exact surface eigenvalue {lam_exact} absent; eig={np.round(eig, 6)}")

    # and the recovered residence time equals the analytic tau = 1/k2
    tc = np.array(out["time_constants"])
    tau_exact = 1.0 / K2                               # 2.0 s
    vandv.assert_close(np.min(np.abs(tc - tau_exact)), 0.0,
                       atol=1e-8, what="SSITKA residence time 1/k2")


@pytest.mark.literature
def test_ssitka_surface_eigenvalue_is_coverage_independent():
    """tau = N/F must be recovered for ANY steady coverage (SSITKA invariance)."""
    mkm, mparams = _build_minimal()
    lam_exact = _oracle_surface_eigenvalue()

    for th_As in (0.2, 0.5, 0.8):
        th_star = 1.0 - th_As
        # keep the flux balanced: x_A = k2 th_As / (k1 th_star)
        x_A = K2 * th_As / (K1 * th_star)
        # x_A is a mole fraction at P = 1 bar; complete with B_g
        C_g = jnp.array([x_A, 1.0 - x_A])
        theta = jnp.array([th_star, th_As])
        out = ssitka_response(mkm, mparams, theta, C_g, T=500.0, P=1e5,
                              tau=0.02, tracer_element="A")
        eig = np.array(out["eigenvalues"]).real
        assert np.min(np.abs(eig - lam_exact)) < 1e-9, (
            f"theta_As={th_As}: eigenvalue -k2 not recovered; "
            f"eig={np.round(eig, 6)}")


@pytest.mark.metamorphic
def test_ssitka_tracer_decay_monotonic():
    """The tracked surface label must wash out monotonically (no non-physical
    overshoot).  The old operator produced a non-monotonic A* response."""
    mkm, mparams = _build_minimal()
    theta, C_g = _steady_state()

    t_eval = jnp.linspace(0.0, 20.0, 400)
    out = ssitka_response(mkm, mparams, theta, C_g, T=500.0, P=1e5,
                          tau=0.02, t_eval=t_eval, tracer_element="A")

    resp = np.array(out["response"])
    as_idx = list(mkm.sps).index("A*_s")
    comp = resp[:, as_idx]

    assert abs(comp[0] - 1.0) < 1e-9, f"label should start fully labelled: {comp[0]}"
    d = np.diff(comp)
    assert np.all(d <= 1e-9), f"A* label not monotonically decaying (max Δ={d.max():.3e})"
    assert comp[-1] < 0.05, f"label did not wash out: end={comp[-1]:.3e}"


@pytest.mark.verification
def test_ssitka_signature_carries_washout():
    """The operator MUST accept a residence time and put -1/tau on the gas
    diagonal (the old signature took no V/Q/tau, so the CSTR washout term was
    structurally impossible)."""
    import inspect
    sig = inspect.signature(ssitka_response)
    for name in ("tau", "V", "Q"):
        assert name in sig.parameters, f"ssitka_response missing '{name}' arg"

    mkm, mparams = _build_minimal()
    theta, C_g = _steady_state()

    tau = 0.1
    out = ssitka_response(mkm, mparams, theta, C_g, T=500.0, P=1e5,
                          tau=tau, tracer_element="A")
    R = np.array(out["R"])
    nobs = mkm.nobs
    # A_g is a tracer-carrying gas species -> its diagonal must contain -1/tau
    a_g = list(mkm.sps).index("A_g")
    # diagonal without washout would be -consumption/S; with washout it is
    # strictly more negative by exactly 1/tau. Verify by differencing tau in/out.
    out0 = ssitka_response(mkm, mparams, theta, C_g, T=500.0, P=1e5,
                           tracer_element="A")  # no washout
    R0 = np.array(out0["R"])
    delta = R0[a_g, a_g] - R[a_g, a_g]
    vandv.assert_close(delta, 1.0 / tau, rtol=1e-9, atol=1e-12,
                       what="gas washout -1/tau on operator diagonal")
    # V/Q form must agree with tau form
    outVQ = ssitka_response(mkm, mparams, theta, C_g, T=500.0, P=1e5,
                            V=1.0, Q=1.0 / tau, tracer_element="A")
    assert np.allclose(np.array(outVQ["R"]), R, atol=1e-12), "V/Q != tau form"
