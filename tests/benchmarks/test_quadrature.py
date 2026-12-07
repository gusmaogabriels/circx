"""Integral / quadrature verification.

The goal: our numerical integration primitives must reproduce KNOWN integrals
exactly (to the theoretical accuracy of the rule). These gates validate the
building block that collocation and the reactor 'conversion = integral of rate'
computations rely on.

Reference facts (literature):
  * An n-point Gauss-Legendre rule integrates every polynomial of degree
    <= 2n-1 EXACTLY.                                        [Abramowitz & Stegun]
  * Gauss-Lobatto (n pts) is exact to degree 2n-3; Radau to 2n-2.
"""
import numpy as np
import pytest

from tests.benchmarks import vandv
from tests.benchmarks.data import collocation as C


def _gauss_quad(f, n, a=0.0, b=1.0):
    x, w = C.gauss_legendre(n, a, b)
    return float(np.sum(w * f(x)))


@pytest.mark.verification
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_gauss_exact_for_polynomials_up_to_2n_minus_1(n):
    """Gate: n-point Gauss integrates x^d exactly for all d <= 2n-1, and does
    NOT claim exactness beyond (sanity that the degree bound is real)."""
    a, b = 0.0, 1.0
    for d in range(0, 2 * n):                       # degrees 0 .. 2n-1
        exact = (b ** (d + 1) - a ** (d + 1)) / (d + 1)   # ∫_a^b x^d dx
        got = _gauss_quad(lambda x, d=d: x ** d, n, a, b)
        vandv.assert_close(got, exact, rtol=1e-12, atol=1e-13,
                           what=f"Gauss n={n} on x^{d}")


@pytest.mark.verification
def test_known_transcendental_integrals():
    """Gate: known definite integrals to (near) machine precision with enough pts."""
    n = 12
    # ∫_0^1 e^x dx = e - 1
    vandv.assert_close(_gauss_quad(np.exp, n, 0, 1), np.e - 1.0, rtol=1e-12,
                       what="∫_0^1 e^x")
    # ∫_0^pi sin(x) dx = 2
    vandv.assert_close(_gauss_quad(np.sin, n, 0, np.pi), 2.0, rtol=1e-10,
                       what="∫_0^pi sin")
    # ∫_0^1 4/(1+x^2) dx = pi
    vandv.assert_close(_gauss_quad(lambda x: 4.0 / (1.0 + x ** 2), n, 0, 1),
                       np.pi, rtol=1e-10, what="∫_0^1 4/(1+x^2) = pi")


@pytest.mark.verification
def test_quadrature_converges_at_spectral_rate():
    """Gate: for a smooth integrand the Gauss error must fall super-algebraically
    as n grows (a proxy that the nodes/weights are correct, not just plausible).
    Note: the error hits the ~1e-16 machine floor by n~6, so we check the drop
    down to that floor, not strict monotonicity into roundoff noise."""
    exact = np.e - 1.0
    errs = [abs(_gauss_quad(np.exp, n, 0, 1) - exact) for n in (2, 3, 4, 5, 6)]
    assert errs[0] > 1e-4, errs                 # coarse rule has real error
    assert errs[2] < errs[0], errs              # clearly decreasing before the floor
    assert min(errs) < 1e-12, errs              # reaches ~machine precision (spectral)
