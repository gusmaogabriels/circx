"""Independent coordinate, equilibrium, and derivative checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.mkm.scaling import (
    centered_log_rate,
    reference_temperature,
    reversible_pair,
)

jax.config.update("jax_enable_x64", True)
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
