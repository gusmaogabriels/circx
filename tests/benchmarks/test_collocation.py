"""Orthogonal-collocation verification for the circx GLL collocation solver.

circx implements these operators in ``circx.core.collocation``.
It uses **Gauss-Legendre-Lobatto
(GLL)** collocation on ``N+1`` nodes (both endpoints included):

  * ``_gll_nodes_weights(N)`` -> the N+1 GLL nodes on [-1,1] (endpoints plus the
    zeros of P'_N) and the Lobatto quadrature weights, computed by an *internal*
    Newton iteration on P'_N with the Legendre 3-term recurrence.
  * ``_gll_diff_matrix(nodes)`` -> the barycentric Lagrange differentiation
    matrix D[i,j] = L'_j(x_i).
  * ``gll_setup(N, t0, t1)`` -> the same objects affine-mapped onto [t0,t1].

These are the collocation primitives the PSSH-split PFR solver relies on
(``D @ F = g(F)`` at the interior nodes). We verify them against an INDEPENDENT
oracle, never a snapshot:

  1. NODES  vs an independent exact recomputation (roots of P'_{n-1} via numpy's
     Legendre machinery in ``data/collocation.py``) AND vs the textbook
     closed-form algebraic node values for small N.       [Villadsen & Michelsen]
  2. WEIGHTS vs the exact Lobatto weight formula
        w_i = 2 / (n (n-1) [P_{n-1}(x_i)]^2),  n = N+1.    [Abramowitz & Stegun 25.6]
  3. DEFINING PROPERTY of the differentiation matrix: D differentiates every
     polynomial of degree <= N EXACTLY (D @ x^d = d x^{d-1}); rows sum to zero
     (a constant maps to zero derivative).
  4. DEFINING PROPERTY of the quadrature: the n-point Lobatto rule integrates
     every polynomial of degree <= 2n-3 = 2N-1 exactly, and NOT beyond (the
     degree bound is real, not just plausible).            [Abramowitz & Stegun]
  5. The affine ``gll_setup`` mapping onto a physical interval [t0,t1] is
     consistent: nodes span the interval, weights sum to its length, and the
     scaled D matrix differentiates polynomials in the physical variable.

References
----------
[Villadsen] J. Villadsen, M.L. Michelsen, "Solution of Differential Equation
            Models by Polynomial Approximation", Prentice-Hall, 1978.
[Abramowitz] Abramowitz & Stegun, "Handbook of Mathematical Functions", 1964,
            Table 25.6 (Lobatto nodes/weights, exactness degree 2n-3).
"""
import warnings

import numpy as np
import pytest

from tests.benchmarks import vandv
from tests.benchmarks.data import collocation as C

# The internal GLL primitives are underscore-prefixed, so `import *` on the
# public alias hides them; import the source module directly.
from circx.core.collocation import (
    _gll_nodes_weights,
    _gll_diff_matrix,
    gll_setup,
)

# Node computation evaluates the Legendre recurrence at x = +/-1, where the
# masked (np.where) L'Hopital branch harmlessly divides by (x^2-1)=0.
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

# Polynomial degrees / node counts to sweep (N+1 = number of GLL nodes).
DEGREES = [2, 3, 4, 5, 6, 8]


def _lobatto_weights_exact(nodes, N):
    """Exact Lobatto weights, INDEPENDENT of circx's internal formula.

    For n = N+1 nodes on [-1,1]:  w_i = 2 / (n (n-1) [P_{n-1}(x_i)]^2).
    Uses NumPy's Legendre basis independently of the recurrence in
    circx.core.collocation.                               [Abramowitz & Stegun 25.6]
    """
    n = N + 1
    P_nm1 = np.polynomial.legendre.Legendre.basis(n - 1)
    return 2.0 / (n * (n - 1) * P_nm1(np.asarray(nodes, float)) ** 2)


# ---------------------------------------------------------------------------
# 1. Nodes vs independent reference table + closed form
# ---------------------------------------------------------------------------
@pytest.mark.verification
@pytest.mark.parametrize("N", DEGREES)
def test_gll_nodes_match_lobatto_reference(N):
    """Gate: circx's N+1 GLL nodes equal the reference Gauss-Lobatto nodes
    (independently computed as roots of P'_{n-1} in data/collocation.py)."""
    nodes, _ = _gll_nodes_weights(N)
    ref = C.gauss_lobatto(N + 1, -1.0, 1.0)     # n = N+1 Lobatto points
    vandv.assert_close(np.sort(nodes), np.sort(ref),
                       rtol=0.0, atol=1e-13,
                       what=f"GLL nodes N={N} vs Lobatto reference")
    # endpoints must be exactly +/-1 (the defining Lobatto property)
    assert abs(np.min(nodes) + 1.0) < 1e-14 and abs(np.max(nodes) - 1.0) < 1e-14


@pytest.mark.verification
def test_gll_nodes_closed_form_small_N():
    """Gate: the low-order GLL nodes equal their textbook algebraic values.

    N=2 : {-1, 0, 1}
    N=3 : {-1, -1/sqrt5, 1/sqrt5, 1}      (roots of P'_3 = (15x^2-3)/2)
    N=4 : {-1, -sqrt(3/7), 0, sqrt(3/7), 1}                    [Villadsen]
    """
    vandv.assert_close(np.sort(_gll_nodes_weights(2)[0]),
                       [-1.0, 0.0, 1.0], atol=1e-14, what="GLL N=2 closed form")
    r5 = 1.0 / np.sqrt(5.0)
    vandv.assert_close(np.sort(_gll_nodes_weights(3)[0]),
                       [-1.0, -r5, r5, 1.0], atol=1e-14, what="GLL N=3 closed form")
    r37 = np.sqrt(3.0 / 7.0)
    vandv.assert_close(np.sort(_gll_nodes_weights(4)[0]),
                       [-1.0, -r37, 0.0, r37, 1.0], atol=1e-14,
                       what="GLL N=4 closed form")


# ---------------------------------------------------------------------------
# 2. Weights vs exact Lobatto formula
# ---------------------------------------------------------------------------
@pytest.mark.verification
@pytest.mark.parametrize("N", DEGREES)
def test_gll_weights_match_exact_formula(N):
    """Gate: circx weights equal the exact Lobatto weights (independent formula)."""
    nodes, w = _gll_nodes_weights(N)
    w_exact = _lobatto_weights_exact(nodes, N)
    vandv.assert_close(w, w_exact, rtol=1e-12, atol=1e-14,
                       what=f"GLL weights N={N} vs exact formula")
    # all weights strictly positive (a valid quadrature rule)
    assert np.all(w > 0), f"N={N}: non-positive Lobatto weight {w}"


@pytest.mark.metamorphic
@pytest.mark.parametrize("N", DEGREES)
def test_gll_weights_sum_to_interval_length(N):
    """Gate: quadrature weights sum to the measure of [-1,1] (= 2)."""
    _, w = _gll_nodes_weights(N)
    vandv.assert_close(float(np.sum(w)), 2.0, rtol=0.0, atol=1e-13,
                       what=f"sum of GLL weights N={N}")


# ---------------------------------------------------------------------------
# 3. Differentiation matrix -- defining property
# ---------------------------------------------------------------------------
@pytest.mark.verification
@pytest.mark.parametrize("N", DEGREES)
def test_diff_matrix_differentiates_polynomials_exactly(N):
    """Gate (DEFINING PROPERTY): the GLL differentiation matrix D reproduces the
    exact derivative of every polynomial of degree <= N at the nodes:
        (D @ x^d)_i == d * x_i^{d-1}   for d = 0..N.
    A degree-N nodal polynomial is represented exactly, so its derivative must be
    exact -- this is the sole reason the collocation residual D@F = g(F) is valid.
    """
    nodes, _ = _gll_nodes_weights(N)
    D = _gll_diff_matrix(nodes)
    for d in range(0, N + 1):
        got = D @ (nodes ** d)
        exact = np.zeros_like(nodes) if d == 0 else d * nodes ** (d - 1)
        vandv.assert_close(got, exact, rtol=1e-9, atol=1e-11,
                           what=f"D @ x^{d} (N={N})")


@pytest.mark.metamorphic
@pytest.mark.parametrize("N", DEGREES)
def test_diff_matrix_rows_sum_to_zero(N):
    """Gate: each row of D sums to zero -- D annihilates constants (d/dx of 1 = 0).
    This is the consistency condition that makes the diagonal well defined."""
    nodes, _ = _gll_nodes_weights(N)
    D = _gll_diff_matrix(nodes)
    row_sums = np.sum(D, axis=1)
    vandv.assert_close(row_sums, np.zeros_like(row_sums), atol=1e-11,
                       what=f"D row sums (N={N})")


# ---------------------------------------------------------------------------
# 4. Quadrature exactness degree -- defining property (and its real bound)
# ---------------------------------------------------------------------------
@pytest.mark.verification
@pytest.mark.parametrize("N", DEGREES)
def test_gll_quadrature_exact_to_degree_2n_minus_3(N):
    """Gate (DEFINING PROPERTY): the n-point Lobatto rule (n=N+1) integrates every
    polynomial of degree <= 2n-3 = 2N-1 EXACTLY -- and NOT degree 2n-2 = 2N (the
    degree bound is a real property of the rule, not an accident)."""
    nodes, w = _gll_nodes_weights(N)

    def integ(d):
        # exact  int_{-1}^{1} x^d dx = (1 - (-1)^{d+1}) / (d+1)
        return (1.0 - (-1.0) ** (d + 1)) / (d + 1)

    for d in range(0, 2 * N):                    # degrees 0 .. 2N-1
        got = float(np.sum(w * nodes ** d))
        vandv.assert_close(got, integ(d), rtol=1e-11, atol=1e-12,
                           what=f"Lobatto n={N+1} on x^{d}")

    # The bound is sharp: degree 2N (= 2n-2) is NOT integrated exactly.
    d = 2 * N
    err = abs(float(np.sum(w * nodes ** d)) - integ(d))
    assert err > 1e-6, (
        f"N={N}: Lobatto unexpectedly exact at degree 2N={d} (err {err:.2e}); "
        f"the 2n-3 degree bound should be sharp")


# ---------------------------------------------------------------------------
# 5. Physical-domain affine mapping (gll_setup) consistency
# ---------------------------------------------------------------------------
@pytest.mark.verification
@pytest.mark.parametrize("t0,t1", [(0.0, 1.0), (0.0, 3.5), (-2.0, 4.0)])
def test_gll_setup_physical_mapping(t0, t1):
    """Gate: gll_setup maps nodes/weights/D onto [t0,t1] consistently.

      * nodes are the affine image of the [-1,1] GLL nodes, spanning [t0,t1];
      * weights sum to the interval length (t1 - t0);
      * the scaled matrix D_phys differentiates polynomials in the PHYSICAL
        variable exactly (D_phys @ W^d = d W^{d-1}) up to degree N.
    """
    N = 6
    nodes_p, w_p, D_p = gll_setup(N, t0, t1)
    nodes_p = np.asarray(nodes_p); w_p = np.asarray(w_p); D_p = np.asarray(D_p)

    # nodes = affine image of reference nodes
    ref = np.sort(np.asarray(_gll_nodes_weights(N)[0]))
    expected_nodes = t0 + (t1 - t0) * (ref + 1.0) / 2.0
    vandv.assert_close(np.sort(nodes_p), expected_nodes, atol=1e-12,
                       what=f"gll_setup nodes on [{t0},{t1}]")
    assert abs(np.min(nodes_p) - t0) < 1e-12 and abs(np.max(nodes_p) - t1) < 1e-12

    # weights integrate to the interval length
    vandv.assert_close(float(np.sum(w_p)), t1 - t0, atol=1e-12,
                       what=f"gll_setup weight sum on [{t0},{t1}]")

    # D_phys differentiates physical-variable polynomials exactly
    for d in range(0, N + 1):
        got = D_p @ (nodes_p ** d)
        exact = np.zeros_like(nodes_p) if d == 0 else d * nodes_p ** (d - 1)
        vandv.assert_close(got, exact, rtol=1e-8, atol=1e-9,
                           what=f"D_phys @ W^{d} on [{t0},{t1}]")


@pytest.mark.verification
def test_gll_setup_quadrature_integrates_physical_polynomial():
    """Gate: the physical-domain Lobatto weights integrate a known polynomial on
    [t0,t1] exactly (a smoke test that node/weight scaling agree)."""
    t0, t1, N = 0.0, 3.5, 6
    nodes_p, w_p, _ = gll_setup(N, t0, t1)
    nodes_p = np.asarray(nodes_p); w_p = np.asarray(w_p)
    # integrand 3 W^2 - 2 W + 1  ->  int = W^3 - W^2 + W |_{t0}^{t1}
    f = lambda W: 3.0 * W ** 2 - 2.0 * W + 1.0
    F = lambda W: W ** 3 - W ** 2 + W
    got = float(np.sum(w_p * f(nodes_p)))
    vandv.assert_close(got, F(t1) - F(t0), rtol=1e-11, atol=1e-12,
                       what="gll_setup quadrature of cubic on [0,3.5]")
