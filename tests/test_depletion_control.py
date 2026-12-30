"""Consecutive decay and independent balances on fixed observation clocks."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.mkm.reactors.qb_ode import _A_RADAU3, _stage_linear_solver, build_integrator


jax.config.update("jax_enable_x64", True)
pytestmark = pytest.mark.verification


@pytest.mark.parametrize("source", [0., 1.e-10])
def test_one_way_transfer_preserves_independent_correction(source):
    # A nonzero defect downstream must not perturb the first block.
    J = jnp.array([[-800., 0., 0.], [800., -2., 0.], [0., 2., 0.]])
    factor, solve = _stage_linear_solver(
        _A_RADAU3, 3, "dense", defer_independent=True)
    rhs = jnp.array([[source, 1., -1.], [source, .3, -.3], [source, -.2, .2]])
    h = .2
    actual = solve(factor(J, h), rhs.ravel()).reshape(3, 3)
    first = np.linalg.solve(np.eye(3) + 800.*h*_A_RADAU3, np.full(3, source))
    np.testing.assert_allclose(actual[:, 0], first, atol=0., rtol=1.e-12)
    np.testing.assert_allclose(actual - h*_A_RADAU3@actual@J.T, rhs, atol=1.e-13, rtol=1.e-13)


def test_sampled_decay_and_signed_crossing():
    times = np.array([0., .001, .027, .32, .685, 1.28, 2.73, 4.])
    def solve(log_rate):
        def field(y):
            return jnp.stack((-jnp.exp(log_rate)*y[0], 2.e3*(1.-y[1]), -1.+0.*y[2]))

        integrator = build_integrator(
            field, jax.jacfwd(field), 3, method="radau3", rtol=1.e-5, atol=1.e-9,
            controller_ad="frozen", saveat=times, max_steps=512)
        result = integrator(jnp.ones(3), 0., times[-1], .001)
        return result["ys"], result

    dy, result = jax.jacfwd(solve, has_aux=True)(0.)
    assert result["finished"] and result["sample_mask"].all()
    np.testing.assert_allclose(result["ys"][:, 2], 1.-times, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(dy[:, 0], -times*np.exp(-times), atol=1.e-8, rtol=0.)
    assert np.all(np.asarray(result["ys"])[:, :2] >= 0)
