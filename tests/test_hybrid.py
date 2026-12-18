"""Shared solver criteria and local derivatives of a stationary fit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx

jax.config.update("jax_enable_x64", True)


def test_indefinite_start_implicit_derivatives_and_failures():
    def loss(q, data):
        return 0.5 * jnp.sum((jnp.exp(q) - data) ** 2)

    fit = cx.hybrid_minimizer(loss)
    x = jnp.zeros(2)
    data = jnp.array([5.0, 2.0])
    # The initial Hessian has a negative eigenvalue. The full optimum is log(data).
    expected = np.diag(1 / data)
    np.testing.assert_allclose(jax.jit(fit)(x, data), np.log(data), atol=1e-8)
    for diff in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(diff(fit, 1)(x, data), expected, atol=1e-8)
    assert np.isnan(cx.hybrid_minimizer(loss, maxiter=1)(x, data)).all()
    assert np.isnan(fit(x, data.at[0].set(jnp.nan))).all()
    flat = cx.hybrid_minimizer(lambda q, d: (q.sum() - d) ** 2 / 2)
    assert np.isnan(flat(x, 0.0)).all()
    with pytest.raises(ValueError, match="float64"):
        fit(x.astype(jnp.float32), data)


@pytest.mark.parametrize("optimizer", ["scipy", "newton", "hybrid"])
def test_joint_precision_and_conditional_profiles(optimizer):
    # Joint fit of amplitude and a shared offset, both models affine.
    def build(grid, species, reactions):
        def predict(q):
            y = jnp.array([[2 * q[0] + q[1] + 0.01 * len(reactions), q[1]]])
            return cx.PartitionPrediction(y, 0.01 * jnp.eye(2), y, y, True)

        return predict

    def bounds(data, reference, fits, species, reactions):
        return [0.005], [0.0001]

    kw = dict(
        build=build,
        data=[[4.3, 0.3]],
        initial=[0.2, -0.8],
        targets=lambda q: q[:1],
        grids=[(1, 1), (1, 2)],
        profiles=[0],
        limits=cx.ReductionLimits(0.1, 1, 1, 1, 1, 1, 1, 1),
        equilibrium_reactions=[0],
        score_tol=1e-7,
        maxiter=100,
    )
    for goal in (0.2, 0.16):
        precision = cx.GaussianPrecision(
            requested=[goal], alpha=0.05, family_size=2, bounds=bounds, calibrated_affine=True
        )
        result = cx.fit_partitions(**kw, optimizer=optimizer, precision=precision)
        trial = result.trials[0]
        assert trial.failures == (() if goal == 0.2 else ("precision[0]",))
        assert trial.precision.refit == pytest.approx((-0.005,))
        for fit in [result.reference[-1], trial.fits[-1]]:
            np.testing.assert_allclose(
                fit.parameters, [2.0 if fit is result.reference[-1] else 1.995, 0.3], atol=1e-9
            )
            assert max(fit.score, fit.decrement) <= kw["score_tol"]
            np.testing.assert_allclose(fit.observed, [[0.005]], atol=1e-12)
            np.testing.assert_allclose(
                fit.penalties, (fit.anchors.ravel() - fit.parameters[0]) ** 2 / 0.005, atol=1e-9
            )
    with pytest.raises(ValueError, match="optimizer"):
        cx.fit_partitions(**kw, optimizer="other")
