"""Joint validation of compiled inverse decisions against independent references."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx
from examples.inverse_reduction import inputs

jax.config.update("jax_enable_x64", True)


def test_compiled_joint_selection_and_reuse():
    args = inputs(automatic=True, prefill=True)
    control = cx.fit_partitions(**args)
    y = args.pop("data")
    q = args.pop("initial")
    batch = cx.fit_partitions(
        data=[y, y * [1.003, 1], y], initial=[q, q, q], batch=True, compiled=True, **args
    )
    for result in batch:
        assert result.pssh_species == (2,) and result.equilibrium_reactions == (0,)
        assert [(a.candidate, a.failures) for a in result.nominations] == [
            (a.candidate, a.failures) for a in control.nominations
        ]
        assert len(result.trials[-1].rechecked) == 2
    assert not np.allclose(batch[0].reference[-1].targets, batch[1].reference[-1].targets)
    for result in batch[::2]:
        for ref, trial in zip(
            control.reference + control.trials[-1].fits,
            result.reference + result.trials[-1].fits,
            strict=True,
        ):
            for key in ("parameters", "targets", "observed", "expected", "loss", "penalties"):
                np.testing.assert_allclose(
                    getattr(trial, key), getattr(ref, key), rtol=1e-6, atol=1e-7
                )


def test_compiled_recalibration_and_rank_veto():
    settings = dict(gain=1.0, sigma=1.0, target=1.0, clock=0.0)
    calls = []

    def build(grid, s, r):
        calls.append((grid, s, r))

        def predict(q):
            speed = 0.0 if r else q[1]
            y = jnp.array([[settings["gain"] * q[0] + settings["clock"], speed]])
            return cx.PartitionPrediction(y, jnp.eye(2) * settings["sigma"] ** 2, y, y, True)

        return predict

    def run():
        return cx.fit_partitions(
            build,
            [[[2.0, 0.0]], [[4.0, 0.0]]],
            [[1.0, 0.0], [3.0, 0.0]],
            lambda q: q * settings["target"],
            grids=[(1, 1), (1, 2)],
            limits=cx.ReductionLimits(0.1, 1, 1, 1, 1, 1, 1, 1),
            profiles=[0],
            equilibrium_reactions=[0],
            compiled=True,
            batch=True,
        )

    initial = run()
    assert len(calls) == 4
    settings.update(gain=2.0, sigma=3.0, target=4.0, clock=1.0)
    changed = run()
    assert len(calls) == 8
    for a, b, value in zip(initial, changed, (2.0, 4.0), strict=True):
        assert a.reference[-1].targets[0] == pytest.approx(value)
        assert b.reference[-1].targets[0] == pytest.approx((value - 1) * 2)
        assert b.reference[-1].observed[0, 0] == pytest.approx(36.0)
        assert b.trials[0].failures == ("sensitivity",)
        assert not b.trials[0].refit_attempted


def test_compiled_invalid_input_and_failed_optimum():
    args = inputs()
    with pytest.raises(ValueError, match="aligned"):
        cx.fit_partitions(**args, batch=True, compiled=True)
    with pytest.raises(ValueError, match="nonstationary"):
        cx.fit_partitions(**args, compiled=True, maxiter=1)


def test_precision_joint_rollback_and_batch_isolation():
    def build(grid, s, r):
        def predict(q):
            y = jnp.array([[q[0] + (len(s) + len(r)) / 16]])
            return cx.PartitionPrediction(y, jnp.eye(1), y, y, True)

        return predict

    def precision(data, reference, fits, species, reactions):
        assert reference[-1].targets[0] == pytest.approx(data[0, 0])
        return cx.PrecisionBudget(
            requested=[0.25],
            full_half=[0.125],
            reduced_half=[0.125],
            numerical=[0.03125],
            common=[0.0],
            estimable=[True],
            calibrated=bool(data[0, 0] == 1),
            simultaneous=True,
        )

    first, second = cx.fit_partitions(
        build,
        [[[1.0]], [[2.0]]],
        [[0.0], [0.0]],
        lambda q: q,
        grids=[(1, 1), (1, 2)],
        profiles=[0],
        pssh_species=[0],
        equilibrium_reactions=[0],
        limits=cx.ReductionLimits(0.1, 1, 1, 1, 1, 1, 1, 1),
        precision=precision,
        compiled=True,
        batch=True,
        screen=False,
    )
    assert first.pssh_species == (0,) and not first.equilibrium_reactions
    trial = first.trials[-1]
    assert trial.failures == ("precision[0]",)
    assert trial.precision.refit == pytest.approx((-0.125,))
    assert trial.precision.remaining == (0.09375,)
    assert not second.pssh_species and not second.equilibrium_reactions
    assert all("calibrated" in t.failures[0] for t in second.trials)


def test_precision_boundaries_and_invalid_evidence():
    from dataclasses import replace
    from circx.mkm.inverse.reduction import _precision

    zero = np.zeros(2)
    for unit in (1.0, 1024.0):
        budget = cx.PrecisionBudget(
            requested=[unit, 1],
            full_half=[unit / 4, 0.5],
            reduced_half=[unit / 2, 0.25],
            numerical=[unit / 4, 0.25],
            common=[-unit / 4, 0.0],
            estimable=[True, True],
            calibrated=True,
            simultaneous=True,
        )
        assert not _precision(budget, zero, zero).rejected
        assert _precision(replace(budget, strict=True), zero, zero).rejected == (0,)
        assert _precision(replace(budget, numerical=[unit / 4, 0.5]), zero, zero).rejected == (1,)
        assert _precision(budget, zero, np.array([0, np.nextafter(0.25, 1)])).rejected == (1,)
    for invalid in (
        None,
        replace(budget, estimable=[True, False]),
        replace(budget, numerical=[0]),
        replace(budget, common=[0, np.nan]),
        replace(budget, simultaneous=False),
        replace(budget, full_half=[-1, 1]),
    ):
        with pytest.raises(ValueError, match="precision"):
            _precision(invalid, zero, zero)
