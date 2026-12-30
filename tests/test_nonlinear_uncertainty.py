"""Nonlinear projection, nuisance compensation and strict reduction vetoes."""

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx
from circx.mkm.inverse.reduction import _precision


def _sensor(a, b):
    # Both readings increase in the offset. k >= 0 makes the first monotone in k.
    def bound(x, direction):
        k, offset = x
        signal = np.nextafter(np.nextafter(k * k, direction) + offset, direction)
        return [[signal, offset]]

    return bound(a, -np.inf), bound(b, np.inf)


def _project(**overrides):
    settings = dict(
        data=[[1.0625, 0.0625]],
        sigma=1 / 32,
        lower=[0, -0.5],
        upper=[2, 0.5],
        calibrated=True,
        atol=[1 / 512, 1 / 512],
        enclosures=[_sensor],
    )
    return cx.nonlinear_uncertainty(**(settings | overrides))


def test_unknown_offset_projection_and_units():
    p = _project()
    assert 2 * math.erfc(p.z / math.sqrt(2)) <= p.alpha == 0.05
    assert p.boxes[0]["ambiguous_kept"] and p.boxes[0]["inner"]
    # Subtracting a blank leaves twice the marginal radius on k².
    rad = p.z / 32
    lo = np.array([math.sqrt(1 - 2 * rad), 0.0625 - rad])
    hi = np.array([math.sqrt(1 + 2 * rad), 0.0625 + rad])
    assert np.all(p.lower <= lo) and np.all(p.upper >= hi)
    np.testing.assert_allclose([p.lower, p.upper], [lo, hi], atol=0.005, rtol=0)
    scale = np.array([32, 1024])
    scaled = _project(
        data=1024 * p.data, sigma=32, lower=[0, -512], upper=[64, 512], atol=scale / 512
    )
    np.testing.assert_array_equal(scaled.lower / scale, p.lower)
    np.testing.assert_array_equal(scaled.upper / scale, p.upper)
    wider = _project(observation_error=[[0, 0.01]])
    assert np.all(wider.lower < p.lower) and np.all(wider.upper > p.upper)


def test_disconnected_aliases_and_union_over_models():
    def square(a, b):
        # All endpoints are dyadic with small denominators here.
        ends = a * a, b * b
        return ([0] if a[0] <= 0 <= b[0] else min(ends)), max(ends)

    p = _project(
        data=[1],
        lower=[-3],
        upper=[3],
        atol=[1 / 256],
        enclosures=[square, lambda a, b: (a / 2, b / 2)],
    )
    assert p.lower[0] < -1 < 1 < p.upper[0]
    assert p.boxes[0]["upper"][0] < 1.1 and p.boxes[1]["lower"][0] > 1.8
    assert p.upper[0] > 2
    # With a zero gradient at the origin the nonlinear set still has width.
    flat = _project(data=[0], lower=[-1], upper=[1], atol=[1 / 256], enclosures=[square])
    edge = math.sqrt(flat.z / 32)
    assert flat.lower[0] <= -edge and flat.upper[0] >= edge


def test_missing_blank_or_artificial_nuisance_limit():
    def no_blank(a, b):
        return tuple(np.array(x)[:, :1] for x in _sensor(a, b))

    for settings in [dict(data=[[1.0625]], enclosures=[no_blank]), dict(upper=[2, 0.1])]:
        with pytest.raises(ValueError, match="nuisance bound"):
            _project(**settings)


@pytest.mark.parametrize(
    "settings",
    [
        dict(calibrated=False),
        dict(alpha=True),
        dict(alpha=np.nan),
        dict(alpha=0),
        dict(alpha=1),
        dict(alpha=[0.05]),
        dict(sigma=0),
        dict(sigma=np.inf),
        dict(observation_error=-0.01),
        dict(atol=[0.01, 0]),
        dict(max_boxes=1),
        dict(max_boxes=True),
        dict(enclosures=[]),
        dict(enclosures=[None]),
        dict(enclosures=[lambda a, b: None]),
        dict(enclosures=[lambda a, b: (b, a)]),
        dict(enclosures=[lambda a, b: ([[1, 1]], [[0, 0]])]),
        dict(enclosures=[lambda a, b: ([[0, 0]], [[1, np.nan]])]),
        dict(enclosures=[_sensor, lambda a, b: ([[5, 5]], [[5, 5]])]),
        dict(atol=[1, 0.5], enclosures=[lambda a, b: ([[0, 0]], [[2, 2]])]),
    ],
)
def test_invalid_or_incomplete_evidence(settings):
    with pytest.raises(ValueError):
        _project(**settings)


def test_strict_threshold_and_missing_targets():
    p = _project()
    fit = SimpleNamespace(targets=np.array([1.0]))
    rows = (fit,)

    def budget(width, shift=0.0):
        return p.provider([0], [width], common=lambda *args: [shift], numerical=[0])

    def rejected(width, shift=0.0):
        b = budget(width, shift)(p.data, rows, rows, (), ())
        return _precision(b, fit.targets, fit.targets).rejected

    half = budget(1)(p.data, rows, rows, (), ()).full_half[0]
    assert rejected(half) == (0,)
    assert rejected(np.nextafter(half, np.inf)) == ()
    assert rejected(2 * half, -half) == (0,)
    moved = SimpleNamespace(targets=np.array([1.125]))
    b = budget(0.25)(p.data, rows, (moved,), (), ())
    assert b.reduced_half[0] >= 1.125 - p.lower[0] > b.full_half[0]
    assert _precision(b, fit.targets, moved.targets).rejected == (0,)
    with pytest.raises(ValueError, match="different observations"):
        budget(1)(p.data + 1e-10, rows, rows, (), ())
    with pytest.raises(ValueError, match="target"):
        budget(1)(p.data, rows, (SimpleNamespace(targets=[1, 2]),), (), ())
    with pytest.raises(ValueError):
        budget(1, np.nan)(p.data, rows, rows, (), ())
    with pytest.raises(ValueError):
        p.provider([0, 0], [1, 1], numerical=[0, 0], common=lambda *args: [0, 0])


def test_nonlinear_precision_hook_changes_selection():
    def build(grid, species, reactions):
        def predict(q):
            y = jnp.array([[q[0] ** 2 + q[1], q[1]]])
            return cx.PartitionPrediction(y, jnp.eye(2) / 1024, y, y, True)

        return predict

    p = _project()

    # Two otherwise equivalent candidate partitions. A missing physical
    # shift allowance for the first must not silently become a zero shift.
    def common(data, reference, fits, species, reactions):
        return None if 0 in reactions else [0]

    def fit(width):
        return cx.fit_partitions(
            build,
            p.data,
            [1, 0.0625],
            lambda q: q[:1],
            grids=[(1, 1), (1, 2)],
            profiles=[0],
            equilibrium_reactions=[0, 1],
            limits=cx.ReductionLimits(0.1, 0.25, 0.01, 0.25, 0.1, 1, 0.5, 0.25),
            precision=p.provider([0], [width], common=common, numerical=[0.001]),
            compiled=True,
        )

    with jax.enable_x64():
        wide, tight = fit(0.1), fit(0.05)
    assert wide.trials[0].failures and tight.trials[0].failures
    assert wide.equilibrium_reactions == (1,) and wide.trials[-1].failures
    assert not tight.equilibrium_reactions and tight.trials[1].failures == ("precision[0]",)
