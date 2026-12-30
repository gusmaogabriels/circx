"""Independent balances and observations shared by the reduction and inverse paths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx
jax.config.update("jax_enable_x64", True)


def bed(k, observe):
    # Identical cells exchange material. Their common mode has a scalar oracle.
    matrix = [[1, -1, 0], [0, 1, -1], [0, 0, 1]]

    def coefficients(t, q):
        return jnp.array([1 + t * q[0], k, 3.]), jnp.array([0., 0., 3.])

    return cx.SpatialDiscovery(
        matrix, cx.RouteMassAction(matrix, coefficients),
        lambda g: np.tile([1/k, 0.5, 0.5], (g[0], 1)),
        lambda g: np.linspace(0., 1., g[1] + 1),
        cx.BackwardEuler(), observe, 1., 0.15, 10.,
        transport=lambda t, y, q: y[::-1] - y,
        admissible=lambda t, y, q: jnp.all(y >= 0),
    )


@pytest.mark.parametrize("pssh, qe", [(False, False), (True, False), (False, True), (True, True)])
def test_routes_fused_jacobian_and_physical_covariance(pssh, qe):
    # The ramp slope and sensor gain are both fitted in log coordinates.
    k, grid = 34., (2, 8)
    species, reactions = (0,) if pssh else (), (2,) if qe else ()
    times = np.linspace(0., 1., grid[1] + 1)
    a = cx.exposure_weights(times, [0.08, 0.33, 0.67], [0., 0.15, 0.24])
    b = cx.exposure_weights(times, [0.11, 0.51, 0.89], [0.03, 0.19, 0.])
    scales = np.array([0.02, 0.04])

    def observe(grid, t, y, q, s, r):
        pair = jnp.stack((a @ y[:, -1, 1], b @ y[:, 0, 2]), axis=1)
        return cx.PartitionPrediction(pair, None, None, None, True)

    def reference(slope):
        # Implicit balance for I, total A+B and difference A-B.
        stock, total, diff = 1/k, 1., 0.
        rows = [(0.5, 0.5)]
        dt = 1 / grid[1]
        for time in times[1:]:
            source = 1 + time * slope
            stock = source / k if pssh else (stock + dt * source) / (1 + dt * k)
            added = dt * k * stock
            total += added
            diff = 0. if qe else (diff + added) / (1 + 6 * dt)
            rows.append(((total + diff) / 2, (total - diff) / 2))
        first, second = np.array(rows).T
        return np.column_stack((a @ first, b @ second))

    truth = np.array([0.8, 1.1])
    clean = reference(truth[0])
    target = clean * truth[1]
    # Independent equations are affine in the slope. Differentiate in physical units.
    physical = np.column_stack((
        (truth[1] * (reference(1.) - reference(0.)) / scales).ravel(),
        (clean / scales).ravel(),
    ))
    cov = np.linalg.inv(physical.T @ physical)
    predict = bed(k, observe)(grid, species, reactions)

    def residual(log_params):
        params = jnp.exp(log_params)
        result = predict(params[:1])
        rows = (result.readings * params[1] - target) / scales
        return jnp.where(result.success, rows.ravel(), jnp.nan)

    for mode in ("forward", "reverse"):
        r, jac = cx.compile_residual_jacobian(residual, mode=mode)(np.log(truth))
        np.testing.assert_allclose(r, 0., atol=2e-11)
        np.testing.assert_allclose(jac, physical * truth, atol=3e-11, rtol=1e-12)
        uq = cx.physical_uncertainty(
            jac, np.diag(truth), method="whitened_jacobian", score=jac.T @ r, rcond=1e-8,
        )
        assert uq.rank == 2 and uq.stable.all()
        np.testing.assert_allclose(uq.covariance, cov, rtol=1e-10, atol=1e-13)
