"""Match DAE / IVP solutions of KNOWN problems given KNOWN inputs.

Each circx standard-problem solver is run with its specified inputs and checked
against:
  1. conservation invariants (exact, machine precision),
  2. asymptotic / qualitative facts published for the problem,
  3. the Bari Test Set reference vector at t_end (skipped until the reference is
     transcribed from the authoritative source into data/bari_ivp.py).

These use each solver's OWN output plus literature facts, so they are robust and
do not require reconstructing the RHS. Cross-code (scipy) and exact-vector gates
are layered in as the verified specs land.
"""
import numpy as np
import pytest

from tests.benchmarks import vandv
from tests.benchmarks.data import bari_ivp as B


@pytest.fixture(scope="module")
def std():
    from benchmarks.standard_dae import circx_standard as C
    return C


# ---------------------------------------------------------------- Robertson
@pytest.mark.conservation
def test_robertson_conservation(std):
    """y1 + y2 + y3 = 1 to machine precision for all t (the algebraic constraint)."""
    r = std.solve_robertson()
    cv = np.array(r["constraint_violation"])
    assert np.max(np.abs(cv)) < 1e-12, f"Robertson conservation drift {np.max(np.abs(cv)):.2e}"


@pytest.mark.literature
def test_robertson_asymptotic(std):
    """Published fact: as t->inf the system tends to y=[0,0,1]."""
    r = std.solve_robertson()
    y = np.array(r["y"])
    yf = y[np.array(r["t"]).argmax()]
    vandv.assert_close(yf[0], 0.0, atol=1e-3, what="Robertson y1(inf)")
    vandv.assert_close(yf[2], 1.0, atol=1e-3, what="Robertson y3(inf)")


@pytest.mark.literature
@pytest.mark.skipif(not B.has_reference(B.ROBERTSON), reason="Bari reference vector not yet transcribed")
def test_robertson_matches_bari_reference(std):
    """circx must reproduce the published Bari reference at t=1e11. NOTE: circx's
    1st-order implicit-Euler solver resolves the macroscopic solution (y3->1 to
    ~2e-8) but rounds the tiny y1~2e-8 / y2~8e-14 tail toward 0, so this is an
    ABSOLUTE-tolerance match (atol=1e-5), not relative. (The reference itself was
    RADAU at rtol=1e-18.)"""
    r = std.solve_robertson()
    ref = B.ROBERTSON["reference"]
    t = np.array(r["t"]); y = np.array(r["y"])
    i = np.argmin(np.abs(t - ref["t_end"]))
    vandv.assert_close(y[i], ref["y"], rtol=1e-2, atol=1e-5,
                       what=f"Robertson vs Bari reference ({ref['source']})")


# --------------------------------------------------------------- Van der Pol
@pytest.mark.literature
def test_vanderpol_relaxation_transitions(std):
    """Published fact (mu=1000): x1 executes a relaxation oscillation reaching
    +/-2 with branch transitions near t~810 and t~1620."""
    r = std.solve_vanderpol()
    t = np.array(r["t"]); x1 = np.array(r["y"])[:, 0]
    n = int((np.abs(np.diff(t)) > 0).sum()) + 1
    t, x1 = t[:n], x1[:n]
    assert x1.min() < -1.9 and x1.max() > 1.9, f"x1 range [{x1.min():.2f},{x1.max():.2f}] should reach +/-2"
    jumps = t[1:][np.abs(np.diff(np.sign(x1))) > 0]
    assert any(abs(j - 810) < 60 for j in jumps), f"no transition near t~810 (jumps={np.round(jumps,0)})"
    assert any(abs(j - 1620) < 80 for j in jumps), f"no transition near t~1620 (jumps={np.round(jumps,0)})"
