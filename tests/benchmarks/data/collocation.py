"""Reference orthogonal-collocation nodes and quadrature weights.

These are the roots of the classical orthogonal polynomials and are computed
EXACTLY here (via numpy/scipy) to serve as the reference the circx collocation
implementation must reproduce.

References
----------
[Villadsen] J. Villadsen, M.L. Michelsen, "Solution of Differential Equation
            Models by Polynomial Approximation", Prentice-Hall, 1978.
[Hairer]    E. Hairer, G. Wanner, "Solving ODEs II", Springer, 1996 (Radau IIA).
[Abramowitz] Abramowitz & Stegun, "Handbook of Mathematical Functions", 1964,
            Tables 25.4 (Gauss), 25.6 (Lobatto).
"""
import numpy as np


def gauss_legendre(n, a=0.0, b=1.0):
    """n-point Gauss-Legendre nodes/weights on [a,b]. Roots of P_n."""
    x, w = np.polynomial.legendre.leggauss(n)          # on [-1,1]
    x = 0.5 * (b - a) * x + 0.5 * (a + b)
    w = 0.5 * (b - a) * w
    return np.sort(x), w[np.argsort(x)]


def gauss_legendre_barycentric_weights(x):
    """Barycentric interpolation weights for nodes x (for collocation derivative
    matrices). Returns w_j = 1 / prod_{k!=j}(x_j - x_k)."""
    x = np.asarray(x, float); n = len(x)
    w = np.ones(n)
    for j in range(n):
        w[j] = 1.0 / np.prod([x[j] - x[k] for k in range(n) if k != j])
    return w


def gauss_lobatto(n, a=0.0, b=1.0):
    """n-point Gauss-Lobatto nodes on [a,b] (includes both endpoints).
    Interior nodes are the roots of P'_{n-1}."""
    if n < 2:
        raise ValueError("Lobatto needs n>=2")
    # interior roots of P'_{n-1}
    Pn1 = np.polynomial.legendre.Legendre.basis(n - 1)
    dPn1 = Pn1.deriv()
    interior = np.sort(dPn1.roots().real)
    x = np.concatenate([[-1.0], interior, [1.0]])
    x = 0.5 * (b - a) * x + 0.5 * (a + b)
    return np.sort(x)


def radau_right(n, a=0.0, b=1.0):
    """n-point Radau-IIA nodes on [a,b] (includes the right endpoint b).
    Nodes are the roots of P_n(x) - P_{n-1}(x) on [-1,1] (this polynomial has a
    root at x=+1 since P_n(1)=P_{n-1}(1)=1), then mapped. (P_n + P_{n-1} would
    give the LEFT Radau nodes, which include x=-1.)"""
    from numpy.polynomial import legendre as L
    Pn = L.Legendre.basis(n)
    Pn1 = L.Legendre.basis(n - 1)
    roots = np.sort((Pn - Pn1).roots().real)           # includes x=+1
    x = 0.5 * (b - a) * roots + 0.5 * (a + b)
    return np.sort(x)
