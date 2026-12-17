"""End-to-end numerical resolution controls in actual measurement units."""

import numpy as np
import pytest
import circx as cx


def test_irregular_point_and_finite_readings():
    t = np.array([0.0, 0.03, 0.1, 0.24, 0.3, 1.0])
    a = [0.1, 0.01, 0.24, 0.3, 1.0, 0.0]
    w = [0.2, 0.2, 0.33, 0.5, 0.0, 0.0]
    W = cx.exposure_weights(t, a, w)
    assert (W >= 0).all()
    np.testing.assert_allclose(W.sum(axis=1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(W @ (5 * t + 7), 5 * (np.array(a) + 0.5 * np.array(w)) + 7)
    # Triangle on 0 to 0.1 with a corner at 0.03. Outside the pulse it is zero.
    np.testing.assert_allclose(
        cx.exposure_weights(t, [0, 0.1, 0.02], [0.1, 0.2, 0]) @ np.eye(len(t))[:, 1],
        [0.5, 0.0, 2 / 3],
    )
    np.testing.assert_allclose(cx.exposure_weights([0.0, 0.3], 0.1, 0.2) @ [0.0, 0.3], 0.2)
    for x, d in [(-0.1, 0.0), (0.9, 0.11), (0.2, -0.1), (np.nan, 0.0), (1.0, 1e-20)]:
        with pytest.raises(ValueError):
            cx.exposure_weights(t, x, d)


def test_correlated_record_with_nuisance_matches_normal_equations_and_units():
    t = np.arange(5.0)
    J = np.column_stack([t, np.ones(5)])
    residual = np.array([1.0, 0.5, 1.0, 2.0, 3.0])
    C = 0.5 ** abs(t[:, None] - t)
    g = np.array([2.0, -1.0])

    def run(scale):
        return cx.measurement_change(
            scale * residual,
            np.zeros(5),
            covariance=C * np.outer(scale, scale),
            jacobian=scale[:, None] * J,
            target_gradient=g,
            target_change=0.1,
        )

    info = J.T @ np.linalg.solve(C, J)
    expected = np.linalg.solve(info, J.T @ np.linalg.solve(C, residual))
    err = residual - J @ expected
    for s in [np.ones(5), np.logspace(-4, 4, 5)]:
        d = run(s)
        assert d.estimable and d.rank == 2 and d.worst_reading == 4
        assert d.marginal_max == pytest.approx(3.0)
        assert d.distance**2 == pytest.approx(residual @ np.linalg.solve(C, residual))
        assert d.remaining_distance**2 == pytest.approx(err @ np.linalg.solve(C, err))
        np.testing.assert_allclose(d.parameter_shift, expected)
        assert d.target_shift == pytest.approx(0.1 + g @ expected)
        assert d.target_sd**2 == pytest.approx(g @ np.linalg.solve(info, g))


def test_tiny_signal_and_weak_or_unmeasurable_branch():
    assert cx.measurement_change([1.0e-200], [0.0], sigma=1.0).distance == pytest.approx(
        1.0e-200, abs=0.0
    )

    def check(J, g, **kw):
        return cx.measurement_change(
            [0.0] * len(J), [0.0] * len(J), sigma=1.0, jacobian=J, target_gradient=g, **kw
        )

    for J in [[[1, 1]], [[1, 1], [2, 2]]]:
        assert check(J, [1, 1]).estimable
        d = check(J, [1, 0])
        assert not d.estimable and np.isinf(d.target_sd) and d.target_shift is None
    assert not check([[0, 0]], [1, 0]).estimable
    assert check([[0, 0]], [0, 0]).target_sd == 0.0
    J = [[1.0, 0.0], [0.0, 1e-9]]
    assert check(J, [0.0, 1.0]).target_sd == pytest.approx(1.0e9)
    assert not check(J, [0.0, 1.0], rcond=1.0e-8).estimable


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        dict(sigma=0),
        dict(sigma=[1, np.nan]),
        dict(sigma=1, covariance=np.eye(2)),
        dict(covariance=np.ones((2, 2))),
        dict(covariance=[[1, 0], [0.1, 1]]),
        dict(sigma=1, jacobian=[[1]]),
        dict(sigma=1, target_gradient=[2]),
        dict(sigma=1, target_change=1),
    ],
)
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        cx.measurement_change([0, 1], [0, 2], **kwargs)


def test_joint_record_and_shift_drive_separate_refinements():
    # Each reading is individually within 0.2 sigma at the first comparison.
    # The record is outside. A tiny response amplifies the shift in the fit.
    args = dict(
        solve=lambda x: 1 / (len(x) - 1),
        observe=lambda h, i: np.full(4, h * 0.3),
        grid=[0, 1],
        sigma=1,
        budget=0.2,
    )
    f = cx.refine_measurements(**args)
    assert f.success and len(f.grid) == 9 and f.changes[1] == pytest.approx(1.5)

    def target(h, i):
        return np.full((4, 1), 0.01), 0.0, np.ones(1)

    g = cx.refine_measurements(**args, target=target, target_atol=1.0)
    assert g.success and len(g.grid) == 65
    no = cx.refine_measurements(
        **args,
        target=lambda h, i: (np.ones((4, 2)), 0.0, [1, 0]),
        target_atol=1.0,
        max_refinements=3,
    )
    assert not no.success and no.solution is None and np.isinf(no.changes).all()


def test_rejection_breaks_streak_and_direct_target_change_counts():
    args = dict(grid=[0, 1], sigma=1, budget=1, observe=lambda h, i: np.ones(1))

    def solve(nodes):
        return None if len(nodes) == 5 else 1 / len(nodes)

    r = cx.refine_measurements(solve, **args, target=lambda h, i: ([[1]], h, [0]), target_atol=0.1)
    assert r.success and len(r.grid) == 33 and np.isinf(r.changes[2:4]).all()
    assert r.changes[1] > 1


def test_exposure_matrix_can_be_used_on_frozen_jax_grid():
    import jax
    import jax.numpy as jnp

    w = cx.exposure_weights([0.0, 1.0, 2.0], 0.25, 1.0)

    def observation(x):
        return (w @ jnp.arange(3.0) * x)[0]

    assert jax.jit(jax.grad(observation))(2.0) == pytest.approx(0.75)


def test_same_noise_level_but_different_sensitivity_direction():
    # Both fits have unit local SD and zero nominal refit shift. Rotating
    # the sensitivity makes the same noisy data move the target differently.
    def target(n, i):
        return ([[1.0], [0.0]] if n == 2 else [[0.0], [1.0]]), 0.0, [1.0]

    kwargs = dict(
        solve=len,
        observe=lambda n, i: [0.0, 0.0],
        target=target,
        grid=[0, 1],
        sigma=1.0,
        budget=1.0,
        target_atol=1.0,
    )
    plain = cx.refine_measurements(**kwargs)
    guarded = cx.refine_measurements(**kwargs, noise_radius=1.0)
    assert len(plain.grid) == 5 and len(guarded.grid) == 9
    assert guarded.changes[1] == pytest.approx(2**0.5)
    assert guarded.success


def test_small_rms_but_gain_and_baseline_can_hide_log_rate_shift():
    # Orthogonal signal components. A weak shape change accompanies a strong
    # amplitude change. Free gain absorbs the latter, exposing mesh bias.
    t = np.arange(16) * (2 * np.pi / 16)
    shape, amplitude = np.cos(t), np.sin(t)
    rate = amplitude + 0.1 * shape
    perturbation = 0.016 * shape
    data = amplitude + perturbation

    def compare(J):
        return cx.measurement_change(
            data, amplitude, sigma=0.05, jacobian=J, target_gradient=np.eye(J.shape[1])[0]
        )

    fixed = compare(rate[:, None])
    free = compare(np.column_stack([rate, amplitude, np.ones_like(t)]))
    assert free.distance / np.sqrt(t.size) < 0.25
    assert abs(fixed.target_shift) < 0.002
    assert free.remaining_distance < 1e-12
    assert free.target_shift == pytest.approx(0.16)
    assert free.target_shift > 0.05


def pilot(solve, **options):
    kwargs = dict(grid=(1, 1), limits=(2, 2), consecutive=1, sigma=1.0, budget=1.0)
    return cx.resolve_experiment(solve, lambda x: [x], **(kwargs | options))


def test_no_diagonal_cancellation_or_adding_two_marginal_errors():
    for sign in (-1, 1):
        r = pilot(lambda x, t: 0.7 * (x + sign * t))
        assert not r.success and r.solution is None
        assert [row.passed for row in r.checks] == [True, True, False]
        assert r.checks[-1].reading == pytest.approx(1.4)
    r = pilot(lambda x, t: 2.0 * (x - t))
    assert all(not row.passed for row in r.checks)


@pytest.mark.parametrize("axis", [0, 1])
def test_only_refine_failing_axis_and_reuse_shared_edges(axis):
    called = []

    def solve(x, t):
        called.append((x, t))
        return 4.0 / (x, t)[axis]

    r = pilot(solve, limits=(8, 8), consecutive=2)
    assert r.grid == ((8, 4) if axis == 0 else (4, 8))
    assert r.success and len(called) == len(set(called)) == 9
    assert r.solution == 0.5


def test_refit_veto_even_with_passing_readings_and_fallback():
    fits = dict(target=lambda y: ([[0.01]], 0.0, [1.0]), target_atol=0.1)
    alternatives = {"screen fails": lambda *args: None, "reduced": lambda *args: 0.005}
    r = pilot(lambda *_: 0.0, reductions=alternatives, **fits)
    assert r.success and r.model == "full" and r.solution == 0.0
    assert r.checks[-2].axis == "unavailable"
    assert r.checks[-1].target == pytest.approx(5.0)
    assert r.checks[-1].reading < 1
    assert pilot(lambda *_: 0.0, reductions=alternatives).model == "reduced"


def test_reduction_cannot_spend_budget_twice_or_hide_coarse_error():
    for reduced in [lambda x, t, y: y + 0.6, lambda x, t, y: 0 if x == 2 else 4.0]:
        r = pilot(lambda x, t: 0.6 * (x - 1), reductions={"simpler": reduced})
        assert r.model == "full" and not r.checks[-1].passed


def test_missing_target_and_invalid_full_states_never_return_a_model():
    r = pilot(lambda *_: 2.0, target=lambda y: ([[1.0, 1.0]], 0.0, [1.0, 0.0]), target_atol=0.1)
    assert not r.success and np.isinf(r.checks[-1].target)
    for invalid in (None, np.nan):
        r = pilot(lambda x, t: invalid if x == 2 else 1.0)
        assert not r.success and r.grid == (2, 1) and r.model is None


@pytest.mark.parametrize(
    "options",
    [
        dict(grid=(1, 0)),
        dict(limits=(2, False)),
        dict(consecutive=1.1),
        dict(grid=(3, 1)),
        dict(reductions={"full": None}),
    ],
)
def test_validate_before_solving(options):
    with pytest.raises(ValueError):
        pilot(lambda *_: pytest.fail("must not solve"), **options)


def test_sensitivity_can_independently_limit_resolution_and_reduction():
    def target(x):
        return [[x, 1.0], [0.0, 1.0]], 0.0, [1.0, 0.0]

    args = dict(
        grid=(1, 1),
        limits=(2, 16),
        budget=1.0,
        covariance=np.eye(2),
        target=target,
        target_atol=1.0,
        consecutive=1,
    )

    def plan(**options):
        return cx.resolve_experiment(
            lambda x, t: 1.0 + 1.0 / t, lambda y: [1.0, 1.0], **args, **options
        )

    assert plan().grid == (2, 2)
    r = plan(jacobian_atol=[0.15, 0.01], reductions={"QE": lambda *_: 1.5})
    assert r.grid == (2, 8) and r.model == "full"
    assert r.checks[-1].sensitivity > 1
    for tol in (0.0, np.nan, [[[0.1]]]):
        with pytest.raises(ValueError):
            plan(jacobian_atol=tol)


@pytest.mark.parametrize("temperatures", [[350., 410., 480.], [410., 410., 410.]])
def test_physical_uncertainty_in_centered_thermal_coordinates(temperatures):
    # Physical coordinates are H (kJ/mol), S (J/mol/K). Fit H/(RT0) and
    # S/R - H/(RT0). The off-diagonal term is essential for recovering S.
    gas_constant, reference = 8.314, 410.
    transform = gas_constant * np.array([[reference / 1000., 0.], [1., 1.]])
    jac = np.column_stack((-1000. / np.array(temperatures), np.ones(3))) / gas_constant
    cov = np.diag([.01, .02, .04]) + .002
    rows = []
    for gradient in [*np.eye(2), jac[1]]:
        def evaluate(mapping):
            return cx.measurement_change(
                [.1, -.2, .3], np.zeros(3), covariance=cov, jacobian=jac @ mapping,
                target_gradient=mapping.T @ gradient,
            )

        physical, scaled = evaluate(np.eye(2)), evaluate(transform)
        identifiable = temperatures[0] != temperatures[1] or np.array_equal(gradient, jac[1])
        assert physical.estimable == scaled.estimable == identifiable
        if identifiable:
            np.testing.assert_allclose(scaled.target_shift, physical.target_shift, atol=1e-11)
            np.testing.assert_allclose(scaled.target_sd, physical.target_sd, rtol=1e-12)
            rows.append(scaled.influence)
        else:
            assert np.isinf(scaled.target_sd) and scaled.target_shift is None

    if len(rows) == 3:
        expected = np.linalg.inv(jac.T @ np.linalg.solve(cov, jac))
        physical_influence = np.array(rows[:2])
        np.testing.assert_allclose(physical_influence @ physical_influence.T, expected, rtol=1e-12)
