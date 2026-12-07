"""Meta-tests: verify the V&V helpers and literature-data oracles are themselves
correct. If these fail, no method gate built on them can be trusted."""
import numpy as np
import pytest

from tests.benchmarks import vandv
from tests.benchmarks.data import analytical as A
from tests.benchmarks.data import collocation as C


@pytest.mark.verification
def test_observed_order_recovers_known_slopes():
    hs = np.array([0.1, 0.05, 0.025, 0.0125])
    vandv.assert_order(hs, hs ** 2, expected=2.0, what="h^2 sequence")   # 2nd order
    vandv.assert_order(hs, hs ** 1, expected=1.0, what="h^1 sequence")   # 1st order


@pytest.mark.verification
def test_self_converged_gate_catches_nonconvergence():
    vandv.assert_self_converged([0.40, 0.464, 0.4655, 0.4656], rtol=1e-2, what="ok")
    with pytest.raises(AssertionError):
        vandv.assert_self_converged([0.0, 0.21, 0.46, 0.92], rtol=1e-2, what="drifting")


@pytest.mark.oracle
@pytest.mark.skipif(not vandv.mp_available(), reason="mpmath not installed")
def test_mpmath_oracle_solves_known_root():
    # x^2 - 2 = 0  ->  sqrt(2)
    root = vandv.newton_root_mp(lambda x: [x[0] * x[0] - 2.0], [1.5], dps=40)
    vandv.assert_close(root[0], np.sqrt(2.0), rtol=1e-12, what="mpmath sqrt(2)")


@pytest.mark.conservation
def test_atom_matrix_and_balance():
    labels = ["CO2", "H2", "CO", "H2O", "CH3OH"]
    A_mat, els = vandv.atom_matrix(labels)
    assert set(els) == {"C", "H", "O"}
    # CO2 + 3 H2 -> CH3OH + H2O is atom-balanced
    n_in = np.array([1.0, 3.0, 0.0, 0.0, 0.0])
    n_out = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    vandv.assert_atoms_conserved(labels, n_in, n_out, atol=1e-12)


@pytest.mark.literature
def test_reactor_closed_forms_self_consistent():
    k, tau = 2.0, 1.5
    # PFR converts more than CSTR for the same k*tau (first order) -- textbook fact
    assert A.pfr_first_order_conversion(k, tau) > A.cstr_first_order_conversion(k, tau)
    # limits
    vandv.assert_close(A.pfr_first_order_conversion(k, 0.0), 0.0, atol=1e-15, what="PFR X(0)")
    vandv.assert_close(A.cstr_first_order_conversion(k, 1e6), 1.0, rtol=1e-5, what="CSTR X(inf)")
    # Langmuir monotone in P, saturates at 1
    P = np.linspace(0, 100, 50)
    th = A.langmuir_coverage(0.5, P)
    vandv.assert_monotone_increasing(P, th, what="Langmuir theta(P)")
    assert th[-1] < 1.0 and th[-1] > 0.9


@pytest.mark.literature
def test_thiele_effectiveness_limits():
    # eta -> 1 as phi -> 0 (kinetic control); eta -> 1/phi as phi -> inf (diffusion)
    vandv.assert_close(A.thiele_effectiveness_slab(1e-6), 1.0, rtol=1e-6, what="slab eta(0)")
    big = A.thiele_effectiveness_slab(50.0)
    vandv.assert_close(big, 1.0 / 50.0, rtol=1e-3, what="slab eta(large)~1/phi")


@pytest.mark.verification
def test_collocation_nodes_match_reference_polynomials():
    # Gauss-Legendre nodes are symmetric about the midpoint and match numpy
    x, w = C.gauss_legendre(5, 0.0, 1.0)
    vandv.assert_close(np.sum(w), 1.0, rtol=1e-14, what="GL weights sum to interval length")
    vandv.assert_close(x + x[::-1], np.ones_like(x), atol=1e-12, what="GL node symmetry")
    # Radau-IIA includes the right endpoint
    xr = C.radau_right(4, 0.0, 1.0)
    vandv.assert_close(xr[-1], 1.0, atol=1e-12, what="Radau includes right endpoint")
    # Lobatto includes both endpoints
    xl = C.gauss_lobatto(5, 0.0, 1.0)
    vandv.assert_close([xl[0], xl[-1]], [0.0, 1.0], atol=1e-12, what="Lobatto endpoints")
