"""Analytic controls for inverse selection and joint likelihood derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx
from circx.mkm.inverse._compiled import information as _information
from circx.mkm.inverse.reduction import _relative

jax.config.update("jax_enable_x64", True)
LIMITS = cx.ReductionLimits(0.05, 0.25, 0.01, 0.1, 0.1, 1.0, 0.5, 0.25)


def test_combined_changes_and_refit_rollback():
    # Mean(q)=q+offset. Four independent readings give SE=0.5.
    # Each hypothesis alone costs 0.06 SE. Combining the two costs 0.12 SE.
    def build(grid, s, r):
        def predict(q):
            shift = 0.03 * (len(s) + len(r))
            y = jnp.full((4, 1), q[0] + shift)
            return cx.PartitionPrediction(y, jnp.eye(1), q * 0.0, y[:1], True)

        return predict

    result = cx.fit_partitions(
        build,
        np.ones((4, 1)),
        [0.8],
        lambda q: q,
        grids=[(1, 5), (1, 10)],
        limits=LIMITS,
        profiles=[0],
        pssh_species=[1],
        equilibrium_reactions=[2],
    )
    first, second = result.trials
    assert not first.failures and first.fits[-1].parameters[0] == pytest.approx(0.97)
    assert second.failures == ("target",) and second.changes["target"] == pytest.approx(0.12)
    assert second.changes["profile"] == pytest.approx(0.12**2 + 2 * 0.12 * 1.95996398454)
    assert result.pssh_species == (1,) and not result.equilibrium_reactions


def test_lost_exchange_invalid_solve_and_validation_veto():
    def build(grid, s, r):
        def predict(q):
            # The full model is linear in both coordinates. QE erases speed.
            y = q.at[1].set(0.0) if r else q
            return cx.PartitionPrediction(
                y[None], jnp.eye(2), y * 0.0, q[None] + (1 if s == (1,) else 0), s != (0,)
            )

        return predict

    result = cx.fit_partitions(
        build,
        np.zeros((1, 2)),
        [0.0, 0.0],
        lambda q: q,
        grids=[(1, 1), (1, 2)],
        limits=LIMITS,
        profiles=[1],
        pssh_species=[0, 1],
        equilibrium_reactions=[0],
    )
    a, b, c = result.trials
    assert "invalid simulation" in a.failures[0]
    assert b.failures == ("validation",)
    assert c.failures == ("sensitivity",) and c.changes["sensitivity"] == pytest.approx(1.0)
    assert not any(t.refit_attempted for t in result.trials)
    assert not result.pssh_species and not result.equilibrium_reactions


def test_grid_control_and_unconverged_fit():
    def build(grid, s, r):
        def predict(q):
            y = jnp.exp(q[None]) + grid[0]
            return cx.PartitionPrediction(y, jnp.eye(1), y, y, True)

        return predict

    def fit(grids, **kw):
        return cx.fit_partitions(
            build,
            [[5.0]],
            [0.0],
            jnp.exp,
            grids=grids,
            limits=LIMITS,
            profiles=[0],
            pssh_species=[2],
            **kw,
        )

    with pytest.raises(ValueError, match="refinement grids"):
        fit([(1, 2), (2, 2)])
    with pytest.raises(ValueError, match="finite reference failed refinement"):
        fit([(1, 2), (2, 1), (2, 2)])
    with pytest.raises(ValueError, match="nonstationary"):
        fit([(1, 1), (1, 2)], maxiter=1)


def test_information_with_estimated_variance_and_coupled_direction():
    # N observations of N(mu,sigma²), with fitted mu and log sigma.
    jac = np.tile([1.0, 0.0], (4, 1, 1))
    A = _information(jac, np.array([[4.0]]), np.array([[[0.0, 8.0]]]))
    np.testing.assert_allclose(A.T @ A, np.diag([1.0, 8.0]))
    # Every individual column changes by only 0.04, but jointly they fail 0.05.
    B = np.eye(4) + 0.02 * np.ones((4, 4))
    assert _relative(np.eye(4), B, 1e-7) == pytest.approx(0.08)


def test_estimated_noise_mle_and_curvature():
    _check_noise_fit(False)


def test_compiled_noise_mle_and_curvature():
    _check_noise_fit(True)


def _check_noise_fit(compiled):
    # Closed-form MLE of mean and SD. The noise score needs the log determinant.
    def build(grid, s, r):
        def predict(q):
            y = jnp.full((4, 1), q[0])
            return cx.PartitionPrediction(y, jnp.exp(2 * q[1]) * jnp.eye(1), y, y, True)

        return predict

    data = np.array([[1.0], [2.0], [3.0], [4.0]])
    result = cx.fit_partitions(
        build,
        data,
        [2.0, 0.0],
        lambda q: jnp.array([q[0], jnp.exp(q[1])]),
        grids=[(1, 5), (1, 10)],
        limits=LIMITS,
        profiles=[0, 1],
        compiled=compiled,
        pssh_species=[1],
    )
    assert not result.trials[0].failures
    best = result.trials[0].fits[-1]
    np.testing.assert_allclose(best.targets, [data.mean(), data.std()], rtol=1e-7)
    for cov in (best.observed, best.expected):
        np.testing.assert_allclose(cov, np.diag([data.var() / 4, data.var() / 8]), atol=1e-7)


def _fit_scalar(signal, data, covariance=None, **options):
    def build(grid, s, r):
        def predict(q):
            y = signal(q[0], grid[1] == 5, bool(s))
            c = jnp.eye(y.shape[1]) if covariance is None else covariance
            return cx.PartitionPrediction(y, c, q * 0, y, True)

        return predict

    return cx.fit_partitions(
        build,
        data,
        [0.0],
        lambda q: q,
        grids=[(1, 5), (1, 10)],
        limits=LIMITS,
        profiles=[0],
        pssh_species=[1],
        **options,
    )


def test_raw_score_and_agreement_at_the_optimum_can_mislead():
    # A tiny initial score hides a 0.9 SD displacement. Newton must take
    # the correction even though the score is already below tolerance.
    small = _fit_scalar(lambda q, c, s: jnp.array([[1e-8 * q]]), [[0.9]])
    fit = small.reference[-1]
    assert fit.parameters[0] == pytest.approx(9e7, rel=1e-10)
    assert fit.decrement <= 1e-7
    for covariance in (fit.observed, fit.expected):
        np.testing.assert_allclose(covariance, [[1e16]], rtol=1e-12)
    with pytest.raises(ValueError, match="profile"):
        _fit_scalar(lambda q, c, s: jnp.array([[q + c * q**3]]), [[0.0]])
    with pytest.raises(ValueError, match="likelihood"):
        _fit_scalar(lambda q, c, s: jnp.array([[q, 0.2 * c]]), [[0.0, 10.0]])
    with pytest.raises(ValueError, match="insufficient precision"):
        _fit_scalar(lambda q, c, s: jnp.array([[q + s * q**3, 1e10]]), [[0.0, 0.0]])


def test_reduction_and_grid_drifts_add_against_the_fine_reference():
    for shift, accepted in [(0.03, False), (0.02, True)]:
        result = _fit_scalar(lambda q, c, s: jnp.full((4, 1), q + shift * (c + s)), np.ones((4, 1)))
        t = result.trials[0]
        assert t.changes["combined_target"] == pytest.approx(4 * shift)
        assert t.failures == (() if accepted else ("combined_target",))


def test_information_and_likelihood_use_the_same_symmetric_covariance():
    c = jnp.array([[1.0, 1.0 - 9e-13], [1.0 - 1e-13, 1.0]])
    fit = _fit_scalar(lambda q, c, s: jnp.array([[q, -q]]), [[0.0, 0.0]], c).reference[-1]
    np.testing.assert_allclose(fit.observed, fit.expected, rtol=1e-9)


def test_screen_changes_work_but_preserves_veto():
    def run(screen):
        return _fit_scalar(lambda q, c, s: jnp.array([[q, s * 2.0]]), [[0.0, 0.0]], screen=screen)

    early, late = (run(mode).trials[0] for mode in (True, False))
    assert not early.refit_attempted and late.refit_attempted
    assert "readings" in early.failures and "readings" in late.failures


@pytest.mark.parametrize("change", ["offset", "noise"])
def test_neighborhood_and_noise_veto_at_identical_fit(change):
    def build(grid, s, r):
        def predict(q):
            y = jnp.array([[q[0], 0.0, 0.0]])
            z = y * (1 + 0.15 * ((grid[1] == 5) + bool(s))) if change == "offset" else y
            c = jnp.diag(
                jnp.array([1.0, 100.0, 1.0] if s and change == "noise" else [1.0, 1.0, 100.0])
            )
            return cx.PartitionPrediction(y, c, q * 0, z, True)

        return predict

    result = cx.fit_partitions(
        build,
        np.zeros((1, 3)),
        [0.0],
        lambda q: q,
        grids=[(1, 5), (1, 10)],
        limits=LIMITS,
        profiles=[0],
        pssh_species=[1],
        offsets=[[1.0]],
    )
    trial = result.trials[0]
    if change == "offset":
        assert trial.failures == ("combined_validation",)
        assert trial.changes["combined_validation"] == pytest.approx(0.3)
    else:
        assert trial.failures == ("noise",)
        assert trial.changes["noise"] == pytest.approx(99.0)
