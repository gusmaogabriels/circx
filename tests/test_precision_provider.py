"""Known-noise affine confidence budgets and protected batch decisions."""

from dataclasses import replace
from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx

jax.config.update("jax_enable_x64", True)


def test_simultaneous_widths_and_derivatives():
    provider = cx.GaussianPrecision(
        requested=[1, 1],
        family_size=3,
        alpha=0.05,
        calibrated_affine=True,
        bounds=lambda *args: None,
    )
    # The two targets share noise. Bonferroni needs no independence between them.
    z = -NormalDist().inv_cdf(0.05 / 12)
    covariance = jnp.array([[9.0, 1.0], [1.0, 4.0]])
    width = jax.jit(provider.half_widths)
    np.testing.assert_allclose(width(covariance), [3 * z, 2 * z], rtol=1e-13)
    tangent = np.zeros((2, 2, 2))
    tangent[0, 0, 0], tangent[1, 1, 1] = z / 6, z / 4
    for jac in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jac(width)(covariance), tangent, rtol=1e-13)
    with pytest.raises(ValueError):
        width(jnp.eye(3))
    for bad in (
        dict(alpha=1.0),
        dict(calibrated_affine=False),
        dict(family_size=1),
        dict(requested=[np.nan]),
        dict(bounds=None),
    ):
        with pytest.raises(ValueError):
            replace(provider, **bad)


def test_joint_uncertainty_with_unknown_offset_and_shift():
    # One nuisance offset shared by the signal and a blank channel.
    def build(grid, species, reactions):
        slope, intercept = (1.998, 0.01) if reactions else (2.0, 0.0)

        def predict(q):
            y = jnp.array([[slope * q[0] + q[1] + intercept, q[1]]])
            return cx.PartitionPrediction(y, 0.01 * jnp.eye(2), y, y, True)

        return predict

    # Six estimators across the three datasets and two model choices.
    z = -NormalDist().inv_cdf(0.05 / 12)
    full = z * np.sqrt(0.02) / 2
    reduced = z * np.sqrt(0.02) / 1.998

    def bounds(data, reference, fits, species, reactions):
        assert reactions == (0,) and not species
        x = reference[-1].targets[0]
        if data[0, 0] > 6:
            return None
        # Worst change in inferred amplitude for means in the finite interval.
        return [(abs(0.002 * x - 0.01) + 0.002 * full) / 1.998], [0.001]

    provider = cx.GaussianPrecision(
        requested=[0.1915],
        alpha=0.05,
        family_size=6,
        calibrated_affine=True,
        bounds=bounds,
    )
    results = cx.fit_partitions(
        build,
        [[[4.3, 0.3]], [[1.3, 0.3]], [[8.3, 0.3]]],
        [[1.0, 0.0]] * 3,
        lambda q: q[:1],
        grids=[(1, 1), (1, 2)],
        profiles=[0],
        equilibrium_reactions=[0],
        limits=cx.ReductionLimits(0.05, 0.25, 0.01, 0.25, 0.1, 1, 0.5, 0.25),
        precision=provider,
        compiled=True,
        batch=True,
    )
    first, second, third = [r.trials[0] for r in results]
    assert results[0].equilibrium_reactions == (0,) and not first.failures, first.failures
    assert first.precision.remaining == pytest.approx((0.1915 - reduced - 0.001,))
    assert first.precision.refit == pytest.approx((-0.006 / 1.998,))
    assert second.failures == ("precision[0]",) and not results[1].equilibrium_reactions
    assert third.failures and "precision" in third.failures[0]
    saved = results[0].reference[-1]
    with pytest.raises(ValueError, match="family_size"):
        replace(provider, family_size=2)(
            data=None, reference=(saved,), fits=(saved,), species=(1,), reactions=(0,)
        )
    with pytest.raises(ValueError, match="common and numerical"):
        replace(provider, bounds=lambda *args: 0.0)(None, (saved,), (saved,), (), (0,))
    wrong = replace(saved, observed=saved.expected * 2)
    with pytest.raises(ValueError, match="consistent"):
        provider(np.zeros((1, 2)), (saved,), (wrong,), (), (0,))
