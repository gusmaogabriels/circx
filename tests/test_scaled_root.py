"""Known answers for mixed units, coupled inventories and implicit derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.core.solvers.declared_node import build_declared_node
from circx.core.solvers.scaled_root import scaled_feasible_root

from circx.mkm.scaling import centered_log_rate, reference_temperature, reversible_pair

jax.config.update("jax_enable_x64", True)


def test_nonlinear_coordinates_and_derivatives():
    def solve(p):
        def residual(x):
            return jnp.array([x[0] ** 2 - p * 1e12, x[1] - 1e-12 * x[0]])

        return scaled_feasible_root(
            residual,
            jnp.array([1e6, 0.0]),
            [0.01, 1e-19],
            lambda x: jnp.all(x >= 0),
            state_scales=[1e6, 1e-6],
            row_scales=[1e12, 1e-6],
            iterations=10,
        )

    expected = np.array([1e6, 1e-6])
    np.testing.assert_allclose(jax.jit(solve)(4.0), 2 * expected, atol=0, rtol=1e-12)
    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(derivative(solve)(4.0), expected / 4, atol=0, rtol=1e-12)
    batch = jax.jit(jax.vmap(solve))(jnp.array([1.0, 4.0]))
    np.testing.assert_allclose(batch, [expected, 2 * expected], rtol=1e-12, atol=0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_rejected_states_and_gradients(dtype):
    def failed(p, sx, sf, bound=1e-5):
        return scaled_feasible_root(
            lambda x: x - p,
            jnp.ones(1, dtype),
            bound,
            lambda x: x[0] >= 0,
            state_scales=sx,
            row_scales=sf,
            iterations=2,
        )[0]

    for sx, sf in [(0.0, 1.0), (1.0, -1.0), (jnp.nan, 1.0), (1.0, jnp.inf)]:
        assert jnp.isnan(failed(dtype(1), sx, sf))
    assert jnp.isnan(failed(dtype(1), 1.0, 1.0, 0.0))
    assert jnp.isnan(failed(dtype(-1), 1.0, 1.0))
    assert jnp.isnan(jax.grad(failed)(dtype(-1), 1.0, 1.0))
    with pytest.raises(ValueError):
        failed(dtype(1), [1.0, 1.0], 1.0)


def test_original_tolerance_survives_scaling():
    def check(seed):
        return scaled_feasible_root(
            lambda x: x,
            jnp.array([seed]),
            1e-6,
            lambda x: x[0] >= 0,
            state_scales=1e-6,
            row_scales=1e5,
            iterations=0,
        )

    assert np.isnan(check(2e-6)).all()
    np.testing.assert_allclose(check(5e-7), [5e-7], rtol=1e-14, atol=0)


@pytest.mark.parametrize("mode", ["prescribed", "finite"])
def test_coupled_storage(mode):
    # A reversible exchange between two inventories, with independent
    # conversion factors for gas and surface units.
    options = dict(
        kinetic_rates=lambda c, t, p: p * c - t,
        constraints=lambda c, t, p: jnp.empty((0,), dtype=c.dtype),
        admissible=lambda c, t, p: (c[0] >= 0) & (t[0] >= 0) & (t[0] <= 1),
        gas_kinetic=[[-1]],
        surface_kinetic=[[1]],
        gas_equilibrium=[[]],
        surface_equilibrium=[[]],
        conservation_gas=[[1]],
        conservation_surface=[[1]],
        gas_mode=mode,
        initialization="preserve",
        residual_bounds=[1e-10, 1e-12],
        iterations=4,
    )
    with pytest.raises(ValueError, match="both"):
        build_declared_node(**options, state_scales=1.0)
    original = build_declared_node(**options)
    scaled = build_declared_node(**options, state_scales=[100.0, 1.0], row_scales=[100.0, 1.0])
    gas, beta, dt, rate = 80.0, 25.0, 0.1, 0.05
    loading = beta if mode == "finite" else 0.0
    denom = 1 + dt * (1 + loading * rate)
    theta = dt * rate * gas / denom

    def step(node, p):
        return node.step(jnp.array([gas]), jnp.zeros(1), p, dt, beta, 1.0)

    for node in (original, scaled):
        result = step(node, rate)
        assert result["certificate"]["valid"]
        np.testing.assert_allclose(result["root"], [gas - loading * theta, theta], rtol=1e-13)
        np.testing.assert_allclose(result["certificate"]["conservation_defect"], 0.0, atol=1e-14)
        sensitivity = jax.grad(lambda p: step(node, p)["surface"][0])(rate)
        assert sensitivity == pytest.approx(dt * gas * (1 + dt) / denom**2, rel=1e-12)


def test_bad_callbacks_and_out_of_range_references():
    def run(fn, domain, state=1.0, row=1.0):
        return scaled_feasible_root(
            fn,
            jnp.array([1e-20], dtype=jnp.float32),
            1e-20,
            domain,
            state_scales=state,
            row_scales=row,
            iterations=0,
        )

    with pytest.raises(TypeError, match="residual"):
        run(lambda x: x[0], lambda x: True)
    with pytest.raises(TypeError, match="Boolean"):
        run(lambda x: x, lambda x: x > 0)
    assert np.isnan(run(lambda x: x, lambda x: True, state=1e30)).all()
    assert np.isnan(run(lambda x: x, lambda x: True, row=1e30)).all()


TEMPERATURES = np.array([373.15, 403.15, 433.15, 463.15, 523.15, 623.15])


def test_centered_kinetics_and_reversibility():
    t = TEMPERATURES
    t0 = reference_temperature(t)
    b = 62000 / (8.314 * t0)
    kp = 3e9
    a = np.log(kp) - b
    for exponent in (0, 1, -0.5):
        log_k = centered_log_rate(a, b, t, t0, log_prefactor_ratio=exponent * np.log(t / t0))
        k, kr = reversible_pair(log_k, np.log(1e-6))
        np.testing.assert_allclose(
            k, kp * (t / t0) ** exponent * np.exp(-62000 / (8.314 * t)), rtol=2e-14
        )
        np.testing.assert_allclose(k / kr, 1e-6, rtol=1e-14)
    jac = jax.jacfwd(lambda p: centered_log_rate(*p, t, t0))(jnp.array([a, b]))
    assert abs(jac[:, 0] @ jac[:, 1]) < 2e-15
    assert np.linalg.matrix_rank(jac) == 2
    assert np.linalg.matrix_rank(jac[:1]) == 1


def test_invalid_temperatures():
    for t in ([], [0], [-10], [np.inf]):
        with pytest.raises(ValueError):
            reference_temperature(t)
    assert np.isnan(centered_log_rate(0.0, 1.0, -1.0, 300.0))
