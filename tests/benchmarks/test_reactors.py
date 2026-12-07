"""Reactor boundary/initial-condition + integration gates against the reactor-
engineering *closed forms* (Fogler, Ch. 5) — an unimpeachable analytical oracle,
never a stored snapshot.

Why a *separate* first-order module (test_convergence.py already runs a PFR)?
------------------------------------------------------------------------------
test_convergence validates the integrators on a two-step Langmuir–Hinshelwood
couple whose reduced gas ODE is  dx/dξ = -a x/(1+b x)  — a coverage-DEPENDENT,
saturating rate whose oracle is the LH transcendental root. That is NOT the
textbook first-order law: it only *degenerates* to  -k x  in the b→0 limit, and
its outlet is NOT 1-exp(-k·τ).  Here we drive the reactors with a *bare*
first-order reaction and check the two canonical Fogler formulas EXACTLY:

    PFR :  X = 1 - exp(-k·τ)          analytical.pfr_first_order_conversion
    CSTR:  X = k·τ / (1 + k·τ)        analytical.cstr_first_order_conversion

Expressing a bare first-order reaction in circx
-----------------------------------------------
circx integrates a PSSH-reduced surface DAE, so a purely-gas mechanism cannot be
built (the SVD site-split needs a real surface). A *single-site spectator*
catalyst degenerates the surface to 0 DOF and breaks ``get_splits``. So we use
the smallest mechanism that (a) has a genuine, non-degenerate PSSH surface and
(b) makes the gas balance EXACTLY first order and coverage-INDEPENDENT:

    R1 (gas)     :  A_g ⇌ B_g              rate = k·x_A  (unimolecular, k_r→0)
    R2 (surface) :  *_s ⇌ Z*_s             rate = k2·θ_*  (site isomerisation)

R1 carries NO site (the gas rate never sees θ), R2 carries NO gas (the surface
never sees the flow), so the two are exactly decoupled.  The gas ODE is then

    dx_A/dξ = M_gas @ r = -(k_f x_A - k_r x_B)  →  -k·x_A     (k_r→0)

with A→B 1:1 (total moles conserved), i.e. *exactly* the Fogler PFR law, while
R2 gives the PSSH solver a real 1-DOF simplex constraint (θ_Z = K2·θ_*,
θ_*+θ_Z = 1) to exercise.  The nondimensionalisation is pinned to α=1, P_bar=1
(P=1e5, ρ_a=N_A, W_ref=F_ref=1) exactly as in test_convergence, so k̃ = exp(logk)
and the dimensionless product "k·τ" is just k̃ over ξ∈[0,1].

Thiele effectiveness factor
---------------------------
circx has NO intraparticle diffusion-reaction solver, so there is no circx path
to drive.  We instead VERIFY the ``analytical`` Thiele helpers (the reference any
future reaction-diffusion path would be graded against) against an INDEPENDENT
finite-difference solution of the reaction-diffusion BVP — a numeric oracle, not
the closed form re-stated.  Marked ``oracle``/``verification`` accordingly.
"""
import numpy as np
import pytest

# Heavy gates (mpmath oracles / MKM solves): nightly-only, excluded from the fast PR gate.
pytestmark = pytest.mark.slow

from tests.benchmarks import vandv
from tests.benchmarks.data import analytical

# --------------------------------------------------------------------------- #
# Bare first-order mechanism (exact, coverage-independent gas kinetics)         #
# --------------------------------------------------------------------------- #
_LOGKR = -40.0                 # reverse rate constants → 0 (irreversible)
_LOG2F = float(np.log(1.0))    # surface iso forward  k2f
_LOG2R = float(np.log(3.0))    # surface iso reverse  k2r → K2 = 1/3, θ_* = 3/4
_NA = 6.022e23                 # ρ_a = N_A ⇒ α = 1 exactly (with W_ref=F_ref=1)


def _build_model():
    import jax.numpy as jnp
    from circx.mkm.pssh import pssh
    # rows: A_g, B_g, *_s, Z*_s ; cols interleaved [R1f, R1r, R2f, R2r]
    M = jnp.array([
        [-1.,  1.,  0.,  0.],   # A_g  (consumed by gas R1)
        [ 1., -1.,  0.,  0.],   # B_g  (produced by gas R1)
        [ 0.,  0., -1.,  1.],   # *_s  (surface iso only)
        [ 0.,  0.,  1., -1.],   # Z*_s (surface iso only)
    ], dtype=jnp.float64)
    sps = ["A_g", "B_g", "*_s", "Z*_s"]
    return pssh(M, sps, fnormalized=False)


def _mparams(k):
    import jax.numpy as jnp
    return [jnp.array([float(np.log(k)), _LOGKR, _LOG2F, _LOG2R], dtype=jnp.float64)]


def _y0():
    import jax.numpy as jnp
    # pure-A feed: F_A=1, F_B=0, θ warmstarted, F_total=1
    return jnp.array([1.0, 0.0, 0.5, 0.5, 1.0], dtype=jnp.float64)


def _run_pfr(mod, k, N, **kw):
    """Integrate the PFR at FIXED step h=1/N (τ_min==τ_max, caps non-binding) and
    return (outlet conversion X, W_final, θ, F_total)."""
    mk = _build_model()
    h = 1.0 / N
    r = mod.solve(mk, _mparams(k), _y0(), t_final=1.0, P=1e5, T=300.0,
                  rhoa=_NA, NA=_NA, tau_min=h, tau_max=h,
                  max_dxg=1e9, max_dxl=1e9, max_rel_dxg=1e9,
                  budget=N + 5, warmstart=True, **kw)
    yf = np.array(r["y_final"])
    nobs = mk.nobs
    fg = yf[:nobs]
    X = 1.0 - float(fg[0] / fg.sum())
    theta = yf[nobs:nobs + 2]
    return X, float(r["W_final"]), theta, float(fg.sum())


# k·τ ladder (τ=1 over ξ∈[0,1]; only the product k·τ enters the closed form).
_KTAU = [0.1, 0.5, 1.0, 2.0, 3.0]
# Richardson step ladder for the order-of-accuracy gate (one representative k).
_NS = [6, 12, 24, 48, 96]
_K_ORDER = 1.0


@pytest.fixture(scope="module")
def pfr_ktau():
    """circx outlet conversion at the finest step over the k·τ ladder."""
    from circx.mkm.reactors import circx_integrator as ccspax
    out = []
    for k in _KTAU:
        X, W, theta, Ftot = _run_pfr(ccspax, k, N=96)
        out.append({"k": k, "X": X, "W": W, "theta": theta, "Ftot": Ftot})
    return out


@pytest.fixture(scope="module")
def pfr_order():
    """circx (Heun) over the fixed-step ladder at one k, for Richardson order."""
    from circx.mkm.reactors import circx_integrator as ccspax
    vals, Wf = [], []
    for N in _NS:
        X, W, _, _ = _run_pfr(ccspax, _K_ORDER, N)
        vals.append(X)
        Wf.append(W)
    exact = float(analytical.pfr_first_order_conversion(_K_ORDER, 1.0))
    return {"hs": [1.0 / n for n in _NS], "vals": vals, "Wf": Wf, "exact": exact}


# =========================================================================== #
# PFR  —  X = 1 - exp(-k·τ)   [Fogler, Ch. 5]                                   #
# =========================================================================== #
@pytest.mark.literature
def test_pfr_first_order_matches_fogler(pfr_ktau):
    """Finest circx PFR outlet must reproduce X = 1-exp(-k·τ) across k·τ."""
    for row in pfr_ktau:
        exact = float(analytical.pfr_first_order_conversion(row["k"], 1.0))
        vandv.assert_close(row["X"], exact, rtol=0, atol=5e-5,
                           what=f"PFR X(kτ={row['k']}) vs Fogler 1-exp(-kτ)")


@pytest.mark.literature
def test_pfr_lands_at_reactor_outlet(pfr_ktau):
    """The fixed-step scheme must integrate to EXACTLY ξ=1 (else conversion is
    read at the wrong axial position and the Fogler comparison is meaningless)."""
    for row in pfr_ktau:
        assert abs(row["W"] - 1.0) < 1e-9, f"W_final={row['W']} != 1 (kτ={row['k']})"


@pytest.mark.conservation
def test_pfr_total_moles_conserved(pfr_ktau):
    """A→B is 1:1, so total gas flow is invariant along the PFR (this is what
    lets X = F_A/ΣF map to the closed form). Machine-precision balance."""
    for row in pfr_ktau:
        assert abs(row["Ftot"] - 1.0) < 1e-9, \
            f"total flow not conserved: {row['Ftot']} (kτ={row['k']})"


@pytest.mark.conservation
def test_pfr_surface_at_iso_equilibrium(pfr_ktau):
    """The decoupled surface iso R2 (*_s⇌Z*_s, K2=1/3) must sit at its PSSH
    equilibrium θ_*=3/4, θ_Z=1/4 and sum to one along the whole reactor —
    confirming the surface solve runs and stays on the simplex."""
    for row in pfr_ktau:
        vandv.assert_sums_to_one(row["theta"], atol=1e-10, what="site balance")
        vandv.assert_close(row["theta"], [0.75, 0.25], rtol=0, atol=1e-8,
                           what=f"iso coverage (kτ={row['k']})")


@pytest.mark.verification
@pytest.mark.slow
def test_pfr_heun_second_order(pfr_order):
    """circx (Heun predictor-corrector) must show observed order ≈ 2 against the
    EXACT Fogler outlet — the gate that catches silent under-resolution."""
    errs = [abs(v - pfr_order["exact"]) for v in pfr_order["vals"]]
    assert min(errs) < 1e-4, f"Heun errors suspiciously large: {errs}"
    p = vandv.assert_order(pfr_order["hs"], errs, expected=2.0, slack=0.4,
                           what="PFR ccspax Heun (bare first-order)")
    assert p < 3.0, f"order {p:.2f} implausibly high — check the oracle"


@pytest.mark.verification
def test_pfr_self_converged(pfr_order):
    """Outlet conversion must STOP moving as h→0 (independent of any oracle)."""
    vandv.assert_self_converged(pfr_order["vals"], rtol=1e-4,
                                what="PFR outlet conversion")


@pytest.mark.verification
def test_pfr_finest_matches_exact(pfr_order):
    """Finest Heun run vs the analytical Fogler oracle to ~1e-5."""
    vandv.assert_close(pfr_order["vals"][-1], pfr_order["exact"], rtol=0, atol=5e-5,
                       what="PFR finest outlet vs Fogler")


# =========================================================================== #
# CSTR  —  X = k·τ / (1 + k·τ)   [Fogler, Ch. 5]                                #
# =========================================================================== #
# cstr_steady_state gas balance: (C_in-C_g)/τ + (ρ_a W)/(N_A V) M_g@r = 0, with
# r_A = k·x_A and x_A = C_A/ΣC·P_bar. Pinning ρ_a=N_A, W=V=1, P=1e5 (P_bar=1),
# pure-A feed C_in=[1,0] gives ΣC=1 and reduces the balance to the EXACT CSTR
# first-order relation X = Da/(1+Da) with the Damköhler number Da = k·τ.
_KF_CSTR = 1.7
# Da = k*tau in {0.34 .. 3.4}: spans low-to-high conversion while the damped
# fixed point converges quickly. (Very-high-Da tau=5,10 converge slowly and add
# little to the X = kτ/(1+kτ) validation.)
_TAUS = [0.2, 0.5, 1.0, 2.0]


@pytest.fixture(scope="module")
def cstr_sweep():
    from circx.mkm.reactors.cstr_solver import cstr_steady_state
    import jax.numpy as jnp
    mk = _build_model()
    mp = _mparams(_KF_CSTR)
    Cin = jnp.array([1.0, 0.0], dtype=jnp.float64)
    rows = []
    for tau in _TAUS:
        Da = _KF_CSTR * tau
        # Damped direct substitution contracts only for lr < 2/(1+Da); pick a
        # convergent per-case damping so the gate measures the STEADY STATE, not
        # a divergent transient.
        lr = min(0.5, 0.9 / (1.0 + Da))
        sol = cstr_steady_state(mk, mp, Cin, tau=tau, W_cat=1.0, T=300.0, P=1e5,
                                rhoa=_NA, NA=_NA, V=1.0,
                                n_iter_pssh=15, n_iter_gas=800, lr=lr, tol=1e-13)
        X = 1.0 - float(sol["C_g"][0]) / float(Cin[0])
        rows.append({"tau": tau, "Da": Da, "X": X,
                     "resid": float(sol["residual_gas"]),
                     "converged": bool(sol["converged"]),
                     "Ctot": float(sol["C_g"].sum()),
                     "theta": np.array(sol["theta"])})
    return rows


@pytest.mark.literature
def test_cstr_first_order_matches_fogler(cstr_sweep):
    """circx CSTR steady state must reproduce X = k·τ/(1+k·τ) to ~machine eps."""
    for row in cstr_sweep:
        assert row["converged"], \
            f"CSTR not converged at τ={row['tau']} (resid {row['resid']:.1e})"
        exact = float(analytical.cstr_first_order_conversion(_KF_CSTR, row["tau"]))
        vandv.assert_close(row["X"], exact, rtol=0, atol=1e-9,
                           what=f"CSTR X(τ={row['tau']}) vs Fogler kτ/(1+kτ)")


@pytest.mark.conservation
def test_cstr_total_moles_conserved(cstr_sweep):
    """A→B 1:1 ⇒ ΣC = C_in is invariant at the CSTR steady state."""
    for row in cstr_sweep:
        assert abs(row["Ctot"] - 1.0) < 1e-9, \
            f"CSTR total conc drift {row['Ctot']} at τ={row['tau']}"
        vandv.assert_sums_to_one(row["theta"], atol=1e-9, what="CSTR site balance")


@pytest.mark.metamorphic
def test_cstr_conversion_monotone_in_tau(cstr_sweep):
    """Conversion must rise monotonically with residence time (no oracle needed)."""
    taus = [r["tau"] for r in cstr_sweep]
    Xs = [r["X"] for r in cstr_sweep]
    vandv.assert_monotone_increasing(taus, Xs, what="CSTR X(τ)")


@pytest.mark.metamorphic
def test_pfr_beats_cstr_same_ktau():
    """A metamorphic reactor-engineering law: for a positive-order reaction a PFR
    always out-converts a CSTR at the same k·τ (1-e^{-a} > a/(1+a) for a>0).
    Cross-checks that our two INDEPENDENT solvers respect the ordering, not just
    each its own oracle."""
    from circx.mkm.reactors import circx_integrator as ccspax
    from circx.mkm.reactors.cstr_solver import cstr_steady_state
    import jax.numpy as jnp
    a = 1.5
    X_pfr, _, _, _ = _run_pfr(ccspax, a, 96)
    mk = _build_model()
    lr = min(0.5, 0.9 / (1.0 + a))
    sol = cstr_steady_state(mk, _mparams(a), jnp.array([1.0, 0.0]), tau=1.0,
                            W_cat=1.0, T=300.0, P=1e5, rhoa=_NA, NA=_NA, V=1.0,
                            n_iter_pssh=15, n_iter_gas=800, lr=lr, tol=1e-13)
    X_cstr = 1.0 - float(sol["C_g"][0])
    assert X_pfr > X_cstr + 1e-6, f"PFR {X_pfr} should beat CSTR {X_cstr} at kτ={a}"


# =========================================================================== #
# Thiele effectiveness factor  —  analytical helper vs INDEPENDENT FD BVP       #
# =========================================================================== #
def _eta_slab_fd(phi, N=6000):
    """Independent oracle: finite-difference solution of the isothermal 1st-order
    reaction-diffusion BVP in a SLAB.  u'' = φ² u on x∈[0,1], u'(0)=0 (symmetry),
    u(1)=1 (surface).  η = <u> over the slab.  No use of the tanh closed form."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.integrate import trapezoid
    h = 1.0 / N
    x = np.linspace(0.0, 1.0, N + 1)
    main = np.full(N + 1, -2.0 - (phi * h) ** 2)
    lower = np.ones(N)
    upper = np.ones(N)
    A = sp.diags([lower, main, upper], [-1, 0, 1], format="lil")
    b = np.zeros(N + 1)
    A[0, 0] = -2.0 - (phi * h) ** 2   # ghost node u_{-1}=u_1 (symmetry)
    A[0, 1] = 2.0
    A[N, :] = 0.0
    A[N, N] = 1.0                       # Dirichlet surface
    b[N] = 1.0
    u = spla.spsolve(A.tocsr(), b)
    return float(trapezoid(u, x))


def _eta_sphere_fd(phi_s, N=6000):
    """Independent oracle: FD solution of the 1st-order reaction-diffusion BVP in
    a SPHERE.  (1/r²)(r² u')' = φ_s² u on r∈[0,1], u'(0)=0, u(1)=1.
    η = 3∫₀¹ r² u dr.  φ_s = R·√(k/D) is the sphere Thiele modulus."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.integrate import trapezoid
    h = 1.0 / N
    r = np.linspace(0.0, 1.0, N + 1)
    main = np.full(N + 1, -2.0 / h**2 - phi_s**2)
    upper = np.zeros(N)
    lower = np.zeros(N)
    i = np.arange(1, N)                     # interior rows
    lower[i - 1] = 1.0 / h**2 - 1.0 / (r[i] * h)   # (i, i-1)
    upper[i] = 1.0 / h**2 + 1.0 / (r[i] * h)       # (i, i+1)
    main[0] = -6.0 / h**2 - phi_s**2        # l'Hôpital at r→0
    upper[0] = 6.0 / h**2
    main[N] = 1.0                           # Dirichlet surface (lower[N-1]=0)
    A = sp.diags([lower, main, upper], [-1, 0, 1], format="csr")
    b = np.zeros(N + 1)
    b[N] = 1.0
    u = spla.spsolve(A, b)
    return float(3.0 * trapezoid(r**2 * u, r))


@pytest.mark.oracle
@pytest.mark.parametrize("phi", [0.1, 0.5, 1.0, 2.0, 5.0])
def test_thiele_slab_vs_fd_bvp(phi):
    """analytical.thiele_effectiveness_slab (η=tanh φ/φ) must match an INDEPENDENT
    finite-difference BVP solution (not the closed form re-stated)."""
    eta_ref = _eta_slab_fd(phi)
    eta = float(analytical.thiele_effectiveness_slab(phi))
    vandv.assert_close(eta, eta_ref, rtol=0, atol=1e-5,
                       what=f"slab η(φ={phi}) vs FD BVP oracle")


@pytest.mark.oracle
@pytest.mark.parametrize("phi", [0.2, 0.5, 1.0, 2.0])
def test_thiele_sphere_vs_fd_bvp(phi):
    """analytical.thiele_effectiveness_sphere vs an INDEPENDENT spherical FD BVP.
    The helper's φ is the R/3 convention, so φ_s = 3φ in the FD solve."""
    eta_ref = _eta_sphere_fd(3.0 * phi)
    eta = float(analytical.thiele_effectiveness_sphere(phi))
    vandv.assert_close(eta, eta_ref, rtol=0, atol=1e-5,
                       what=f"sphere η(φ={phi}) vs FD BVP oracle")


@pytest.mark.metamorphic
def test_thiele_limits_and_monotonicity():
    """Physical limits with no oracle: η→1 as φ→0 (no diffusion limitation),
    η is monotone-decreasing in φ, 0<η≤1, and the slab asymptote η→1/φ holds."""
    phis = np.array([1e-4, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
    eta = analytical.thiele_effectiveness_slab(phis)
    assert abs(eta[0] - 1.0) < 1e-6, f"η(φ→0)={eta[0]} should →1"
    assert np.all(eta > 0) and np.all(eta <= 1.0 + 1e-12), f"η out of (0,1]: {eta}"
    assert np.all(np.diff(eta) < 0), f"η not monotone decreasing: {eta}"
    # strong-diffusion asymptote η ≈ 1/φ for a slab
    assert abs(eta[-1] * 30.0 - 1.0) < 1e-3, f"η·φ={eta[-1]*30.0} should →1 (φ=30)"
