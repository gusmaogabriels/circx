"""Adversarial controls for the opt-in experimental evidence check."""

from dataclasses import fields, replace
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx

jax.config.update("jax_enable_x64", True)
COMPLETE = cx.AxialEvidence(**{k.name: (0, 0) for k in fields(cx.AxialEvidence)})


def test_vetoes_missing_or_failed_conditions_including_rounded_ties():
    assert COMPLETE.decision == "pass"
    for field in fields(COMPLETE):
        unknown = replace(COMPLETE, **{field.name: None})
        assert unknown.decision == "unresolved" and unknown.missing == (field.name,)
        failed = replace(COMPLETE, **{field.name: (np.nextafter(1.0, 2.0), 1.0)})
        assert failed.decision == "reject" and failed.violations == (field.name,)
    assert cx.AxialEvidence(storage=(1, 0)).decision == "reject"
    assert cx.AxialEvidence(residual=(np.int64(1), 1)).residual == (1.0, 1.0)
    for bad in [
        (np.nan, 1),
        (0, np.inf),
        (-1, 1),
        (False, 1),
        (1, -1),
        (2**53 + 1, 2**53),
        (1, 0, 1),
        [0, 1],
        "pass",
    ]:
        with pytest.raises(ValueError, match="residual"):
            cx.AxialEvidence(residual=bad)


def _fit(callback, **kwargs):
    def build(grid, s, r):
        def predict(q):
            # Only the second PSSH option changes the common prediction.
            y = jnp.full((2, 1), q[0] + int(1 in s))
            return cx.PartitionPrediction(y, jnp.eye(1), q * 0, y[:1], True)

        return predict

    return cx.fit_partitions(
        build,
        np.ones((2, 1)),
        [1.0],
        lambda x: x,
        grids=kwargs.pop("grids", [(1, 4), (2, 2), (2, 4)]),
        limits=cx.ReductionLimits(0.1, 0.2, 0.1, 0.2, 0.2, 1.0, 0.1, 0.2),
        compiled=True,
        profiles=[0],
        pssh_species=[0, 1],
        equilibrium_reactions=[0],
        axial_check=callback,
        **kwargs,
    )


def test_joint_replay_cannot_override_failed_model_or_corrupt_parent():
    log = []

    def validate(data, grids, reference, proposal):
        np.testing.assert_array_equal(data, np.ones((2, 1)))
        log.append(proposal.added)
        reference[-1].parameters[0] = 99
        proposal.fits[-1].parameters[0] = 99
        if proposal.equilibrium_reactions:
            return replace(COMPLETE, precision=None, storage=(0.02, 0.01))
        return COMPLETE

    fast = _fit(validate, early_checks=("readings",))
    exhaustive = _fit(validate, screen=False)
    assert log == [("PSSH", 0), ("QE", 0)] * 2
    for result in (fast, exhaustive):
        first, bad, last = result.trials
        assert not first.failures and first.fits[-1].parameters[0] == pytest.approx(1.0)
        assert result.reference[-1].parameters[0] == pytest.approx(1.0)
        assert bad.common["readings"] == 1.0 and "readings" in bad.failures
        assert bad.axial is None
        assert last.axial.decision == "reject"
        assert last.failures == ("axial violation: storage", "axial unresolved: precision")
        assert result.pssh_species == (0,) and not result.equilibrium_reactions
    assert not fast.trials[1].refit_attempted and exhaustive.trials[1].refit_attempted


def test_unknown_evidence_retains_full_and_invalid_verifier_aborts():
    assert not _fit(lambda *a: cx.AxialEvidence()).pssh_species
    with pytest.raises(TypeError, match="AxialEvidence"):
        _fit(lambda *a: True)
    with pytest.raises(ValueError, match="spatial"):
        _fit(lambda *a: COMPLETE, grids=[(1, 2), (1, 4)])
    for plan in [("target",), ("extent", "extent")]:
        with pytest.raises(ValueError, match="early_checks"):
            _fit(None, early_checks=plan)
    with pytest.raises(ValueError, match="early_checks"):
        _fit(None, early_checks=("noise",), screen=False)


def test_empty_cell_one_sided_check_vetoes_agreeing_branch_derivatives():
    # At zero the implausible branch is invisible to a dot-product test.
    def measured(x):
        return jnp.where(x > 0.0, 2 * x, x)

    x = jnp.array(0.0)
    jv = jax.jvp(measured, (x,), (jnp.array(1.0),))[1]
    assert jv == jax.grad(measured)(x)
    gaps = [float(abs((measured(x + h) - measured(x)) / h - jv)) for h in (1e-5, 1e-6)]
    assert replace(COMPLETE, derivative=(max(gaps), 1e-7)).decision == "reject"
