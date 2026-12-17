"""Independent physical-coordinate and cutoff controls."""

import numpy as np
import pytest
from circx import physical_uncertainty


def uq(A, D, method="whitened_jacobian", **kw):
    return physical_uncertainty(
        A, D, method=method, score=kw.pop("score", np.zeros(len(D[0]))), rcond=1e-7, **kw
    )


@pytest.mark.parametrize("temperatures", [[350.0, 410.0, 480.0], [410.0] * 3])
def test_thermal_targets(temperatures):
    T = np.array(temperatures)
    D = 8.314 * np.array([[0.41, 0.0], [1.0, 1.0]])
    P = np.column_stack((-1000 / T, np.ones(3))) / 8.314
    C = np.diag([0.01, 0.02, 0.04]) + 0.002
    J = np.column_stack((1 - 410 / T, np.ones(3)))
    np.testing.assert_allclose(P @ D, J, atol=1e-14)
    targets = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -0.41], [1.0, -0.51]])
    w = np.linalg.solve(np.linalg.cholesky(C), J)
    x = uq(w, targets @ D)
    if T[0] == T[1]:
        assert x.rank == 1 and x.stable.tolist() == [False, False, True, False]
        assert np.isnan(x.covariance[1, 2]) and np.isinf(x.covariance[0, 0])
        assert x.covariance[2, 2] == pytest.approx(
            (0.41 * 8.314) ** 2 / np.linalg.solve(C, np.ones(3)).sum()
        )
    else:
        _, r = np.linalg.qr(np.linalg.solve(np.linalg.cholesky(C), P))
        expected = np.linalg.solve(r.T, targets.T)
        assert x.rank == 2 and x.stable.all()
        np.testing.assert_allclose(x.covariance, expected.T @ expected, rtol=1e-11)
        for method in ("observed", "expected", "gauss_newton"):
            y = uq(w.T @ w / 3, targets @ D, method, count=3)
            np.testing.assert_allclose(y.covariance, x.covariance, rtol=1e-11)


def test_wide_and_near_cutoff():
    u = uq([[1, 1, 0]], [[1, 1, 0], [0, 0, 1]])
    assert u.stable.tolist() == [True, False] and u.leakage[1] == 1
    for method, a in [("expected", [1, 4e-14]), ("whitened_jacobian", [1, 2e-7])]:
        u = uq(np.diag(a), np.eye(2), method)
        assert u.ranks.tolist() == [2, 2, 1] and u.estimable.all()
        assert u.stable.tolist() == [True, False] and np.isinf(u.covariance[1, 1])


def test_bad_inference():
    for kw in [dict(active=True), dict(count=2, score=[0, 6e-8]), dict(method="unknown")]:
        with pytest.raises(ValueError):
            uq(np.eye(2), np.eye(2), **kw)
    for A in [np.diag([-1, 2]), [[1, 1], [0, 1]], [[1, np.nan], [np.nan, 1]]]:
        with pytest.raises(ValueError):
            uq(A, np.eye(2), "observed")


@pytest.mark.parametrize("method", ["observed", "whitened_jacobian"])
def test_roundoff_does_not_create_an_estimable_direction(method):
    v = np.array([1.0, 3.0])
    m = np.outer(v, v) if method == "observed" else np.ones((2, 2))
    u = physical_uncertainty(m, np.eye(2), method=method, score=np.zeros(2), rcond=1e-20)
    np.testing.assert_array_equal(u.ranks, [1, 1, 1])
    assert not u.stable.any()


def test_small_units_do_not_hide_asymmetry_or_large_standardized_score():
    with pytest.raises(ValueError, match="symmetric"):
        uq(np.array([[1.0, 0.8], [0.0, 1.0]]) * 1e-18, np.eye(2), "observed")
    with pytest.raises(ValueError, match="retained"):
        uq([[1e-8]], [[1e-8]], score=[9e-9])
