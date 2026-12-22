"""Independent controls for stoichiometric and fitted subspaces."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx import physical_uncertainty
from circx.core.decomposition import decompose_stoichiometry, get_svd

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("sigma, cutoff, rank", [
    (1e-8, 1e-6, 0), (1e-8, 1e-10, 1), (1e-12, 1e-12, 1),
    (1e-13, 1e-14, 1), (1., 1., 1), (0., 0., 0),
])
def test_surface_projection_uses_the_selected_cutoff(sigma, cutoff, rank):
    # The entire gas direction lies in the surface kernel.
    matrix = jnp.array([[0., sigma], [2., 0.]])
    parts = decompose_stoichiometry(matrix, 1, prec=cutoff)
    assert get_svd(matrix[:1], threshold=cutoff)["Vr"].shape == (2, rank)
    assert parts["Vro"].shape == (2, rank)
    assert parts["svd_pssh"]["Vr"].shape == (1, rank)
    assert parts["svd_pssh"]["Vn"].shape == (1, 1-rank)


@pytest.mark.parametrize("method", ["whitened_jacobian", "expected", "observed", "gauss_newton"])
def test_rescaling_cannot_hide_a_completely_unmeasured_parameter(method):
    # With observations of x alone and y = scale*q, x+y remains unestimable
    # for every nonzero scale, however small its component in the q direction.
    for scale in (1., 1e-11, 1e11):
        w = np.array([[1., 0.]])
        d = np.array([[1., scale], [1., 0.]])
        out = physical_uncertainty(
            w if method == "whitened_jacobian" else w.T @ w, d, method=method,
            score=np.zeros(2), rcond=1e-7,
        )
        assert out.estimable.tolist() == out.stable.tolist() == [False, True]
        assert np.isposinf(out.covariance[0, 0]) and np.isnan(out.covariance[0, 1])
        assert out.covariance[1, 1] == pytest.approx(1.)


@pytest.mark.parametrize(
    "matrix, rank",
    [
        ([[1, -1, 0], [0, 1, -1]], 2),
        ([[1, -1, 0], [0, 1, -1], [1, 0, -1]], 2),
        ([[1, -1, 0], [0, 1, -1], [1, 0, -1], [2, -2, 0]], 2),
        (np.eye(3), 3),
        (np.zeros((3, 2)), 0),
        (np.empty((2, 0)), 0),
    ],
)
def test_range_and_kernel_are_complementary(matrix, rank):
    m = np.asarray(matrix, dtype=float)
    rows, cols = m.shape
    factors = get_svd(jnp.asarray(m))
    u, v = factors["Ur"], factors["Vr"]
    left, right = factors["Un"], factors["Vn"]
    assert u.shape == (rows, rank) and v.shape == (cols, rank)
    assert left.shape == (rows, rows - rank) and right.shape == (cols, cols - rank)
    np.testing.assert_allclose(m @ right, 0, atol=2e-12)
    np.testing.assert_allclose(left.T @ m, 0, atol=2e-12)
    np.testing.assert_allclose(v @ v.T + right @ right.T, np.eye(cols), atol=2e-12)
    np.testing.assert_allclose(u @ factors["S"] @ v.T, m, atol=2e-12)
    np.testing.assert_allclose(factors["S"] @ factors["Sinv"], np.eye(rank), atol=2e-12)


def test_surface_routes_preserve_unobserved_internal_cycle():
    # A -> I -> B and A -> B share a gas conversion. The contrast is unobservable.
    matrix = np.array([[-1., 0., -1.], [0., 1., 1.], [0., 0., 0.], [1., -1., 0.]])
    parts = decompose_stoichiometry(jnp.asarray(matrix), 3)
    hidden = parts["Vnl"] @ parts["svd_pssh"]["Vn"]
    direction = np.array([1., 1., -1.])
    np.testing.assert_allclose(hidden @ hidden.T, np.outer(direction, direction) / 3, atol=1e-12)
    np.testing.assert_allclose(matrix @ hidden, 0, atol=1e-12)
