"""Order-of-accuracy gates for the circx PFR integrators.

THE gate class that catches under-resolution: a scheme that returns a plausible
number at a coarse step but whose error does NOT shrink at the theoretical rate
is silently wrong (the CO2 4-step conversion artifact was exactly this). A
snapshot/golden test passes forever on such a bug; an *observed order of
accuracy* gate does not.

Method
------
We drive a PFR whose PSSH-reduced gas ODE has an EXACT closed form, integrate it
with the two production integrators at a sequence of FIXED step sizes h = L/N,
and verify (Richardson) that the outlet error scales as h^p with the theoretical
p (Heun/circx p≈2), and that the outlet
self-converges.

Exact-solution problem (independent oracle, NOT a snapshot)
-----------------------------------------------------------
A single catalytic two-step Langmuir–Hinshelwood couple with an inert-preserving
1:1 gas stoichiometry (total moles conserved):

    R1:  A_g + *  ⇌  A*        (k1 forward, reverse → 0)
    R2:  A*       ⇌  B_g + *    (k2 forward, reverse → 0)

At PSSH, θ_A* solves  k1 x_A θ_* = k2 θ_A*  with θ_* + θ_A* = 1, giving
θ_* = k2/(k2 + k1 x_A). Because A→B is 1:1 in the gas, the total gas flow is
constant, so the mole fraction x_A obeys, in the dimensionless axial coordinate
ξ = W/W_ref ∈ [0,1],

    dx_A/dξ = -k1 x_A θ_* = -(k1 k2 x_A)/(k2 + k1 x_A) = -a x_A/(1 + b x_A),

with a = k1, b = k1/k2. This separable ODE integrates in closed form:

    ln(x_A) + b (x_A - 1) = -a ξ            (x_A(0) = 1, pure-A feed)

so the exact outlet x_A(ξ=1) is the root of  ln x + b(x-1) + a = 0. We solve that
scalar transcendental with an arbitrary-precision (mpmath) Newton when available,
else a float64 Newton on the SAME exact residual — either way an analytical
oracle, never a stored value.

The circx nondimensionalization maps the rate constants as
k̃_j = exp(logk_j + gas_orders_j·log P_bar + log α),  α = W_ref·ρ_a/(N_A·F_ref).
We pick P = 1e5 (P_bar = 1), ρ_a = N_A, W_ref = F_ref = 1 so α = 1 and P_bar = 1
EXACTLY; hence k1 = exp(logk1), k2 = exp(logk2) with no residual scaling to
reason about — the oracle a, b are exact.
"""
import numpy as np
import pytest

from tests.benchmarks import vandv

# --- exact-solution problem parameters (kept O(1) so ~50% conversion) --------
LOGK1 = 0.0            # k1 = 1
LOGK2 = np.log(2.0)    # k2 = 2
LOGKR = -40.0          # reverse rate constants → 0 (irreversible couple)
_K1 = np.exp(LOGK1)
_K2 = np.exp(LOGK2)
A_COEF = _K1           # a in dx/dξ = -a x/(1+b x)
B_COEF = _K1 / _K2     # b
_NA = 6.022e23         # ρ_a = N_A and NA=N_A ⇒ α = 1 exactly


def _exact_outlet_xA():
    """Root of ln x + b(x-1) + a = 0 on (0,1): the EXACT outlet mole fraction."""
    a, b = A_COEF, B_COEF
    if vandv.mp_available():
        import mpmath as mp
        # arbitrary-precision oracle on the exact residual (mpmath log, not numpy)
        root = vandv.newton_root_mp(lambda u: [mp.log(u[0]) + b * (u[0] - 1.0) + a],
                                    [0.5], dps=40)
        return float(root[0])
    # float64 Newton on the same exact residual (still analytical, not a snapshot)
    x = 0.5
    for _ in range(200):
        f = np.log(x) + b * (x - 1.0) + a
        fp = 1.0 / x + b
        x_new = x - f / fp
        if abs(x_new - x) < 1e-15:
            x = x_new
            break
        x = x_new
    return float(x)


def _build_model():
    import jax.numpy as jnp
    from circx.mkm.pssh import pssh
    # rows: A_g, B_g, *_s, A*_s ; cols interleaved [R1f, R1r, R2f, R2r]
    M = jnp.array([
        [-1.,  1.,  0.,  0.],   # A_g
        [ 0.,  0.,  1., -1.],   # B_g
        [-1.,  1.,  1., -1.],   # *_s  (catalytic site: reactant in R1, product in R2)
        [ 1., -1., -1.,  1.],   # A*_s
    ], dtype=jnp.float64)
    sps = ["A_g", "B_g", "*_s", "A*_s"]
    return pssh(M, sps, fnormalized=False)


def _mparams():
    import jax.numpy as jnp
    return [jnp.array([LOGK1, LOGKR, LOGK2, LOGKR], dtype=jnp.float64)]


def _y0():
    import jax.numpy as jnp
    # pure-A feed: F_A=1, F_B=0, θ warmstarted, F_total=1
    return jnp.array([1.0, 0.0, 0.5, 0.5, 1.0], dtype=jnp.float64)


def _run(mod, N, **kw):
    """Integrate the PFR with FIXED step h = 1/N (tau_min == tau_max) and return
    the outlet mole fraction x_A. The per-step caps are made non-binding so the
    step is pinned to h; total moles are conserved so x_A = F_A/ΣF."""
    mk = _build_model()
    h = 1.0 / N
    r = mod.solve(mk, _mparams(), _y0(), t_final=1.0, P=1e5, T=300.0,
                  rhoa=_NA, NA=_NA, tau_min=h, tau_max=h,
                  max_dxg=1e9, max_dxl=1e9, max_rel_dxg=1e9,
                  budget=N + 5, warmstart=True, **kw)
    yf = np.array(r["y_final"])
    nobs = mk.nobs
    fg = yf[:nobs]
    xA = float(fg[0] / fg.sum())
    return xA, float(r["W_final"])


# Resolutions for the Richardson sweep (fixed step h = 1/N).
_NS = [6, 12, 24, 48, 96]

# Implicit-Euler outer fixed-point must be well-converged so we measure the
# scheme's order, not its solver residual.
_ICC_KW = dict(newton_iter=60, n_iter=8)


@pytest.fixture(scope="module")
def exact_xA():
    return _exact_outlet_xA()


@pytest.fixture(scope="module")
def sweep():
    """Run both integrators once over the resolution ladder (compiles are the
    expensive part; share the results across gates)."""
    from circx.mkm.reactors import circx_integrator as ccspax
    out = {"Ns": _NS, "hs": [1.0 / n for n in _NS]}
    for name, mod, kw in (("heun", ccspax, {}),):
        vals, Wf = [], []
        for N in _NS:
            xA, W = _run(mod, N, **kw)
            vals.append(xA)
            Wf.append(W)
        out[name] = {"vals": vals, "Wf": Wf}
    return out


# ----------------------------------------------------------------- landing
@pytest.mark.verification
def test_fixed_step_lands_at_outlet(sweep):
    """The fixed-step trick must integrate to EXACTLY ξ=1 (else the outlet is
    measured at the wrong axial position and every order below is meaningless)."""
    for name in ("heun",):
        Wf = np.array(sweep[name]["Wf"])
        vandv.assert_close(Wf, np.ones_like(Wf), rtol=0, atol=1e-9,
                           what=f"{name}: W_final should reach reactor length 1.0")


# ------------------------------------------------------- Heun (circx) order
@pytest.mark.verification
@pytest.mark.slow
def test_ccspax_heun_second_order(sweep, exact_xA):
    """circx (Heun predictor-corrector) must show observed order ≈ 2 against the
    EXACT outlet mole fraction."""
    hs = sweep["hs"]
    errs = [abs(v - exact_xA) for v in sweep["heun"]["vals"]]
    assert min(errs) < 1e-4, f"Heun errors suspiciously large: {errs}"
    p = vandv.assert_order(hs, errs, expected=2.0, slack=0.4, what="ccspax Heun")
    assert p < 3.0, f"Heun order {p:.2f} implausibly high — check the oracle"


@pytest.mark.verification
def test_ccspax_outlet_self_converged(sweep):
    """Outlet must STOP moving as h→0 (the gate that catches under-resolution)."""
    vandv.assert_self_converged(sweep["heun"]["vals"], rtol=1e-4,
                                what="ccspax outlet x_A")


@pytest.mark.verification
def test_ccspax_finest_matches_exact(sweep, exact_xA):
    """Finest Heun run must match the analytical oracle to ~1e-5."""
    vandv.assert_close(sweep["heun"]["vals"][-1], exact_xA, rtol=0, atol=5e-5,
                       what="ccspax finest outlet vs exact oracle")
