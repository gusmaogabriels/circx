"""Reusable Verification & Validation (V&V) gates for the circx test suite.

The bugs this suite exists to prevent were *reproducible but wrong* (a 4-step
under-resolved CO2 conversion; an implicit-Euler Van der Pol that damped the
relaxation jump). A snapshot/golden test would have passed forever. So these
gates are built around INDEPENDENT ORACLES and CONVERGENCE, not snapshots:

  * verification  -- exact solutions, Method of Manufactured Solutions (MMS),
                     observed order-of-accuracy (Richardson).
  * validation    -- published literature datasets (see data/).
  * oracle        -- arbitrary-precision (mpmath) roots for novel methods.
  * conservation  -- atom / site / invariant balances.
  * metamorphic   -- output relations that must hold with no external oracle.
  * gradient      -- autodiff vs central finite difference.

All helpers are float64 and framework-agnostic (accept numpy arrays).
"""
from __future__ import annotations
import numpy as np

# ---------------------------------------------------------------------------
# Tolerance-aware assertions (never use == on floats)
# ---------------------------------------------------------------------------
def assert_close(actual, desired, rtol=1e-6, atol=1e-12, what=""):
    """Wrapper around numpy.testing.assert_allclose with a labelled message."""
    np.testing.assert_allclose(
        np.asarray(actual, float), np.asarray(desired, float),
        rtol=rtol, atol=atol,
        err_msg=f"{what}: max|Δ|={np.max(np.abs(np.asarray(actual,float)-np.asarray(desired,float))):.3e} "
                f"exceeds rtol={rtol}, atol={atol}",
    )


def rel_err(actual, desired):
    a = np.asarray(actual, float); d = np.asarray(desired, float)
    return float(np.max(np.abs(a - d) / (np.abs(d) + 1e-300)))


# ---------------------------------------------------------------------------
# Verification: order of accuracy / convergence (catches under-resolution)
# ---------------------------------------------------------------------------
def observed_order(hs, errors):
    """Least-squares slope of log(error) vs log(h) => observed convergence order.
    hs, errors: decreasing step sizes and the corresponding errors."""
    hs = np.asarray(hs, float); errors = np.asarray(errors, float)
    m = errors > 0
    p = np.polyfit(np.log(hs[m]), np.log(errors[m]), 1)
    return float(p[0])


def assert_order(hs, errors, expected, slack=0.4, what="scheme"):
    """Gate: the OBSERVED order must be at least (expected - slack)."""
    p = observed_order(hs, errors)
    assert p >= expected - slack, (
        f"{what}: observed order {p:.2f} < expected {expected} (slack {slack}). "
        f"hs={list(np.round(hs,6))} errors={list(np.array(errors))}")
    return p


def assert_self_converged(values, rtol=1e-3, what="quantity"):
    """Gate: a scalar/vector must STOP changing as resolution increases.
    values: outputs at increasing resolution (finest last). The last two must
    agree to rtol. THIS is the gate that would have caught the CO2 4-step bug."""
    values = [np.asarray(v, float) for v in values]
    d = rel_err(values[-2], values[-1])
    assert d < rtol, (
        f"{what}: NOT converged -- last two resolutions differ by {d:.3e} > {rtol}. "
        f"Sequence: {[float(np.max(np.atleast_1d(v))) for v in values]}")
    return values[-1]


# ---------------------------------------------------------------------------
# Oracle: arbitrary-precision root for novel methods (mpmath)
# ---------------------------------------------------------------------------
def mp_available():
    try:
        import mpmath  # noqa: F401
        return True
    except Exception:
        return False


def newton_root_mp(f, x0, dps=50, tol=None, maxsteps=200):
    """Arbitrary-precision multidimensional Newton root of f(x)=0.
    f: takes/returns a list of mpf; x0: starting list. Returns list of floats.
    Use as an INDEPENDENT oracle for PSSH / algebraic solvers."""
    import mpmath as mp
    mp.mp.dps = dps
    if tol is None:
        tol = mp.mpf(10) ** (-(dps - 8))
    sol = mp.findroot(lambda *x: f(list(x)), [mp.mpf(float(v)) for v in x0],
                      solver="mdnewton", tol=tol, maxsteps=maxsteps)
    n = len(x0)
    return [float(sol[i]) for i in range(n)]


# ---------------------------------------------------------------------------
# Conservation gates
# ---------------------------------------------------------------------------
def atom_matrix(species_labels, elements=None):
    """Element-count matrix (n_elements x n_species) from species formulas."""
    import re
    def parse(lbl):
        s = lbl.replace("_g", "").replace("_s", "").replace("*", "")
        c = {}
        for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", s):
            if el:
                c[el] = c.get(el, 0) + (int(n) if n else 1)
        return c
    parsed = [parse(l) for l in species_labels]
    els = elements or sorted({e for p in parsed for e in p})
    A = np.array([[p.get(e, 0) for p in parsed] for e in els], float)
    return A, els


def assert_atoms_conserved(species_labels, n_in, n_out, atol=1e-9, what="atoms"):
    """Gate: gas-phase element balance in == out (holds at any PSSH steady state)."""
    A, els = atom_matrix(species_labels)
    a_in = A @ np.asarray(n_in, float)
    a_out = A @ np.asarray(n_out, float)
    rel = np.abs(a_out - a_in) / (np.abs(a_in) + 1e-30)
    assert np.max(rel) < atol, (
        f"{what}: element balance violated, max rel err {np.max(rel):.3e} "
        f"(elements {els}, in {a_in}, out {a_out})")


def assert_sums_to_one(theta, atol=1e-10, what="site balance"):
    s = float(np.sum(np.asarray(theta, float)))
    assert abs(s - 1.0) < atol, f"{what}: sum(theta)={s:.12f} != 1 (atol {atol})"


# ---------------------------------------------------------------------------
# Metamorphic relations (no oracle needed) -- for novel methods
# ---------------------------------------------------------------------------
def assert_monotone_increasing(xs, ys, what="response"):
    """Gate: ys must be non-decreasing in xs (e.g. conversion vs catalyst weight)."""
    ys = np.asarray(ys, float)
    d = np.diff(ys)
    assert np.all(d >= -1e-9), f"{what}: not monotone increasing (min Δ={d.min():.3e})"
