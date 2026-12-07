"""Gauss–Legendre–Lobatto nodes, quadrature weights and differentiation matrices."""
import numpy as np
import jax.numpy as jnp

def _legendre_poly_and_deriv(N, x):
    """Evaluate Legendre polynomial P_N(x) and its derivative P'_N(x).

    Uses the three-term recurrence.  Operates on numpy scalars/arrays.
    """
    if N == 0:
        return np.ones_like(x), np.zeros_like(x)
    if N == 1:
        return x.copy(), np.ones_like(x)

    P_prev = np.ones_like(x)   # P_0
    P_curr = x.copy()          # P_1

    for k in range(1, N):
        P_next = ((2 * k + 1) * x * P_curr - k * P_prev) / (k + 1)
        P_prev = P_curr
        P_curr = P_next

    # P'_N(x) = N * (x * P_N - P_{N-1}) / (x^2 - 1)  [Bonnet relation]
    # At x = +/-1 use L'Hopital: P'_N(+/-1) = (+/-1)^{N-1} * N*(N+1)/2
    dP = np.where(
        np.abs(x * x - 1.0) < 1e-30,
        np.where(x > 0,
                 N * (N + 1) / 2.0,
                 ((-1.0) ** (N - 1)) * N * (N + 1) / 2.0),
        N * (x * P_curr - P_prev) / (x * x - 1.0)
    )
    return P_curr, dP

def _gll_nodes_weights(N):
    """Compute N+1 Gauss-Legendre-Lobatto nodes and weights on [-1, 1].

    The GLL nodes are the zeros of (1 - x^2) * P'_N(x):
        node_0 = -1,  node_N = +1,  interior = zeros of P'_N(x).

    Interior nodes found by Newton iteration on P'_N(x) starting from the
    Chebyshev-Lobatto points (excellent initial guesses).

    Weights:  w_j = 2 / (N * (N+1) * [P_N(x_j)]^2).
    """
    if N == 0:
        return np.array([0.0]), np.array([2.0])
    if N == 1:
        return np.array([-1.0, 1.0]), np.array([1.0, 1.0])

    nodes = np.zeros(N + 1)
    nodes[0] = -1.0
    nodes[N] = 1.0

    # Initial guesses: Chebyshev-Lobatto points for the interior nodes
    for j in range(1, N):
        nodes[j] = -np.cos(np.pi * j / N)

    # Newton iteration to refine interior nodes (zeros of P'_N)
    for _ in range(30):
        P_N, dP_N = _legendre_poly_and_deriv(N, nodes[1:N])
        # We need zeros of P'_N.  Second derivative from Legendre ODE:
        #   (1-x^2) P''_N - 2x P'_N + N(N+1) P_N = 0
        #   => P''_N = (2x P'_N - N(N+1) P_N) / (1 - x^2)
        x = nodes[1:N]
        d2P_N = (2.0 * x * dP_N - N * (N + 1) * P_N) / (1.0 - x * x)
        delta = -dP_N / d2P_N
        nodes[1:N] += delta
        if np.max(np.abs(delta)) < 1e-16:
            break

    nodes = np.sort(nodes)

    # Weights
    P_N_vals, _ = _legendre_poly_and_deriv(N, nodes)
    weights = 2.0 / (N * (N + 1) * P_N_vals ** 2)

    return nodes, weights

def _gll_diff_matrix(nodes):
    """Barycentric Lagrange differentiation matrix for the GLL nodes.

    D[i,j] = L'_j(x_i)  where L_j is the j-th Lagrange interpolant.

    Computed via the barycentric weight formula for numerical stability.
    Diagonal entries set by the negative-row-sum property (exact for constants).
    """
    n = len(nodes)
    D = np.zeros((n, n))

    # Barycentric weights: lambda_j = 1 / prod_{k != j}(x_j - x_k)
    bw = np.ones(n)
    for j in range(n):
        for k in range(n):
            if k != j:
                bw[j] *= (nodes[j] - nodes[k])
        bw[j] = 1.0 / bw[j]

    # Off-diagonal: D[i,j] = (lambda_j / lambda_i) / (x_i - x_j)
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = (bw[j] / bw[i]) / (nodes[i] - nodes[j])
        # Diagonal: row sums to zero (L_j' are a partition of unity derivative)
        D[i, i] = -np.sum(D[i, :])

    return D

def gll_setup(N, t0, t1):
    """Precompute GLL collocation infrastructure on [t0, t1].

    Args:
        N: polynomial degree (N+1 nodes, including both endpoints).
        t0: left endpoint (typically 0).
        t1: right endpoint (typically t_final / W_final).

    Returns:
        nodes: (N+1,) jax array, physical-domain GLL nodes.
        weights: (N+1,) jax array, quadrature weights on [t0, t1].
        D: (N+1, N+1) jax array, differentiation matrix in physical domain.
    """
    nodes_ref, weights_ref = _gll_nodes_weights(N)
    D_ref = _gll_diff_matrix(nodes_ref)

    # Affine map [-1,1] -> [t0,t1]:  W = t0 + (t1-t0)*(xi+1)/2
    L = t1 - t0
    nodes_phys = t0 + L * (nodes_ref + 1.0) / 2.0
    weights_phys = weights_ref * L / 2.0
    D_phys = D_ref * (2.0 / L)

    # Return as JAX arrays — caller must ensure jax_enable_x64 is set
    return (jnp.asarray(nodes_phys),
            jnp.asarray(weights_phys),
            jnp.asarray(D_phys))
