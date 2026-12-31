"""Local uncertainty for physical targets of an interior fit."""

from dataclasses import dataclass
from math import gcd

import numpy as np

from .measurements import _positive, _real


@dataclass(frozen=True)
class TargetUncertainty:
    """Target diagnostics at the requested cutoff and a decade on either side."""

    method: str
    spectrum: np.ndarray
    cutoffs: np.ndarray
    ranks: np.ndarray
    leakage: np.ndarray
    estimable: np.ndarray
    stable: np.ndarray
    covariance: np.ndarray

    @property
    def rank(self) -> int:
        return int(self.ranks[1])


def _row_support(matrix, left, targets):
    """Test exact row-space membership of the supplied binary64 values.

    Each row can be multiplied by a power of two to obtain integers.
    Divide out common factors after each elimination to limit growth.
    This check only vetoes otherwise eligible rank-deficient estimates.
    """
    # Select independent observations on the retained left subspace.
    # Using every row can restore a discarded direction through roundoff
    # in a Gram matrix. Pivot on leverage, deflating one direction at a time.
    directions = left.copy()
    basis = {}

    def reduce_row(row):
        parts = [float(x).as_integer_ratio() for x in row]
        denominator = max(d for _, d in parts)
        values = [n * (denominator // d) for n, d in parts]
        for pivot, vector in basis.items():
            if values[pivot]:
                a, b = vector[pivot], values[pivot]
                values = [a * x - b * y for x, y in zip(values, vector, strict=True)]
                factor = gcd(*values)
                if factor == 0:
                    return None
                values = [x // factor for x in values]
        return values if any(values) else None

    for _ in range(left.shape[1]):
        norms = np.linalg.norm(directions, axis=1)
        i = np.argmax(norms)
        vector = reduce_row(matrix[i])
        if vector is None or norms[i] == 0:
            return np.zeros(len(targets), dtype=bool)
        pivot = next(j for j, value in enumerate(vector) if value)
        basis[pivot] = vector
        u = directions[i] / norms[i]
        directions -= (directions @ u)[:, None] * u
        directions[i] = 0
    return np.array([reduce_row(row) is None for row in targets])


def physical_uncertainty(
    matrix,
    target_jacobian,
    *,
    method,
    score,
    rcond,
    active=False,
    count=1,
    null_tol=1e-10,
    score_tol=1e-7,
) -> TargetUncertainty:
    """Map scaled fit uncertainty to physical target units on the host.

    Supply rows of d(targets)/d(fit coordinates), including nuisance columns.
    Methods are 'whitened_jacobian', 'expected', 'observed' (Hessian of
    negative log likelihood) and 'gauss_newton'. The latter three take
    square information matrices. Use count=n for a mean score and mean
    information (or a whitened Jacobian divided by sqrt(n)), otherwise 1.

    rcond is relative to the largest singular value, even for information.
    A target must be estimable at all three cutoffs to receive finite
    covariance. For deficient ranks, a target must also belong to the
    exact span of representative float64 input rows. Encode known
    cancellations analytically before passing target derivatives.
    Unsupported diagonals are infinite and cross terms are NaN.
    """
    M = _real(matrix, "matrix")
    D = _real(target_jacobian, "target_jacobian")
    g = _real(score, "score")
    cutoff = _positive(rcond, "rcond")
    tol = _positive(null_tol, "null_tol")
    limit = _positive(score_tol, "score_tol")
    if cutoff >= 0.1 or tol >= 1 or type(count) is not int or count < 1:
        raise ValueError("require rcond < 0.1, null_tol < 1 and positive integer count")
    if (
        M.ndim != 2
        or D.ndim != 2
        or not M.size
        or not D.size
        or M.shape[1] != D.shape[1]
        or g.shape != (M.shape[1],)
        or not all(np.isfinite(x).all() for x in (M, D, g))
    ):
        raise ValueError("expected finite matrices and a score in common coordinates")
    if np.any(active) or np.max(abs(g)) > limit / count:
        raise ValueError("uncertainty requires a stationary interior fit")

    if method == "whitened_jacobian":
        left, s, vt = np.linalg.svd(M, full_matrices=False)
        s[s <= 8 * np.finfo(float).eps * max(M.shape) * s[0]] = 0
        s = np.pad(s, (0, M.shape[1] - len(s)))
    elif method in ("observed", "expected", "gauss_newton"):
        if M.shape[0] != M.shape[1] or not np.allclose(
            M, M.T, rtol=1e-10, atol=8 * np.finfo(float).eps * np.max(abs(M))
        ):
            raise ValueError("information must be symmetric")
        eig, vectors = np.linalg.eigh(M / 2 + M.T / 2)
        floor = 8 * np.finfo(float).eps * len(eig) * np.max(abs(eig))
        if eig[0] < -floor:
            raise ValueError("negative curvature")
        # Forming a Gram matrix loses directions below its own precision.
        eig[eig <= floor] = 0
        s = np.sqrt(eig[::-1])
        vt = vectors.T[::-1]
        left = vt.T
    else:
        raise ValueError("unknown information method")
    s *= np.sqrt(count)
    if not np.isfinite(s).all():
        raise ValueError("nonfinite spectrum")
    cutoffs = cutoff * np.array([0.1, 1.0, 10.0])
    ranks = np.count_nonzero(s > s[0] * cutoffs[:, None], axis=1)
    scale = np.max(abs(D), axis=1)
    if np.any(scale == 0):
        raise ValueError("zero target gradient requires a nonlinear uncertainty check")
    normalized = D / scale[:, None]

    def leakage(rank):
        v = vt[:rank]
        residual = normalized - (normalized @ v.T) @ v
        return np.linalg.norm(residual, axis=1) / np.linalg.norm(normalized, axis=1)

    errors = np.array([leakage(r) for r in ranks])
    eligible = errors <= tol
    # Use unnormalized float64 rows. Normalization can erase a coefficient.
    for rank in np.unique(ranks[ranks < M.shape[1]]):
        rows = ranks == rank
        candidates = eligible[rows].any(axis=0)
        if candidates.any():
            supported = _row_support(M, left[:, :rank], D[candidates])
            eligible[np.ix_(rows, candidates)] &= supported
    estimable = eligible[1]
    stable = eligible.all(axis=0)
    r = ranks[1]
    if np.linalg.norm((vt[:r] @ (count * g)) / s[:r]) > limit:
        raise ValueError("nonstationary score in retained uncertainty units")
    factors = (D[stable] @ vt[:r].T) / s[:r]
    resolved = factors @ factors.T
    if not np.isfinite(resolved).all():
        raise ValueError("covariance overflow")
    cov = np.full((len(D), len(D)), np.nan)
    np.fill_diagonal(cov, np.inf)
    cov[np.ix_(stable, stable)] = resolved
    return TargetUncertainty(method, s, cutoffs, ranks, errors[1], estimable, stable, cov)
