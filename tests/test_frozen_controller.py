"""Compare the frozen PFR derivative to an independent fixed-step recurrence."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx import solve
from circx.mkm.pssh import pssh


@pytest.mark.gradient
def test_frozen_pssh_retries_and_error_caps():
    # A + * <-> A* <-> B + *.  All four rates have a common log multiplier.
    # With x the A fraction, the exact PSSH vacancy is 3/(4+3x).
    with jax.enable_x64(True):
        matrix = jnp.array([[-1., 1., 0., 0.], [0., 0., 1., -1.],
                            [-1., 1., 1., -1.], [1., -1., -1., 1.]])
        model = pssh(matrix, ["A_g", "B_g", "*_s", "A*_s"], fnormalized=False)
        logk = jnp.log(jnp.array([4., 1., 2., 1.]))
        state = jnp.array([1., 0., 3/7, 4/7, 1.])

        def outlet(q):
            out = solve(model, [logk + q], state, 1., P=1e5, T=300.,
                        rhoa=6.022e23, NA=6.022e23, max_dxg=1e9, max_dxl=1e9,
                        max_rel_dxg=1e9, tau_min=1e-10, tau_max=.1, n_iter=5,
                        err_control="both", err_rtol=0., err_atol_gas=1e-4,
                        err_atol_cov=1e-5, freeze_tau=True, budget=256, diagnostics=True)
            return out["y_final"][0], (out["success"], out["n_steps"], out["err_ctrl"])

        q = jnp.float64(0.)
        value, tangent, (ok, count, records) = jax.jvp(
            outlet, (q,), (jnp.float64(1.),), has_aux=True)
        assert bool(ok)
        _, retries, actual, proposal, _ = np.asarray(records[1:int(count)+1]).T
        assert retries.sum() > 0 and len(actual) > 3
        np.testing.assert_array_equal(actual, proposal)
        np.testing.assert_allclose(actual.sum(), 1., rtol=0., atol=1e-12)

        def rate(x):
            return (1 - 9*x) / (4 + 3*x)

        # Complex-step the Heun update with precisely the accepted steps.
        factor = np.exp(1e-22j)
        x = 1.
        for h in actual:
            k = factor * rate(x)
            x += h * (k + factor * rate(x + h*k)) / 2
        np.testing.assert_allclose(value, x.real, atol=1e-11, rtol=0.)
        np.testing.assert_allclose(tangent, x.imag / 1e-22, atol=1e-9, rtol=0.)
        reverse = jax.grad(lambda z: outlet(z)[0])(q)
        np.testing.assert_allclose(reverse, x.imag / 1e-22, atol=1e-9, rtol=0.)
