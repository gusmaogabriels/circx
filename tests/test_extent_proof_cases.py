"""Connect the continuous-time extent-reduction proofs to the CIRCX interface."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

import circx


jax.config.update("jax_enable_x64", True)
pytestmark = pytest.mark.verification


def test_pssh_after_feed_switch_can_pass_while_product_error_persists():
    # C -> P. Restart the reduced problem consistently on the new PSSH root.
    k, old_feed, new_feed = 250., 1., 2.
    part, assess = circx.make_partition_screen(
        [[-1.], [1.]], lambda t, y, p: (k*y[:1], jnp.zeros(1)),
        jnp.array([new_feed/k, 0.]), pssh_species=[0],
        transport=lambda t, y, p: jnp.stack((p, 0.)), state_scales=[1., 1.],
        max_accumulation_rate=.1, min_chemical_throughput=.01,
        min_exchange_rate=.01, balance_fraction=.01, min_decay_times=10.)
    grid = np.array([0., .004, .016, .04])
    result = circx.simulate(part.problem, new_feed, grid=grid, method=circx.BackwardEuler())
    assert result.success
    reduced = np.asarray(part.species_states(result.states))
    # Independent full linear propagator on (C, P, 1) includes feed and storage.
    generator = np.array([[-k, 0., new_feed], [k, 0., 0.], [0., 0., 0.]])
    full = np.array([(expm(t*generator) @ [old_feed/k, 0., 1.])[:2] for t in grid])
    error = reduced-full
    root_change = (new_feed-old_feed)/k
    np.testing.assert_allclose(error[:, 0], root_change*np.exp(-k*grid), atol=1e-14)
    np.testing.assert_allclose(error[:, 1], full[:, 0]-full[0, 0], atol=1e-14)
    accepted = jax.jit(jax.vmap(assess, in_axes=(0, 0, None, None)))(
        grid, full, new_feed, 1.).passed
    assert not accepted[0] and accepted[-1]
    assert error[-1, 0] < 2e-7 and error[-1, 1] > .00399


@pytest.mark.parametrize("k", [20., 200.])
def test_forced_two_step_qe_bounds_both_modes_and_all_species(k):
    feed = 1.5
    matrix = np.array([[-1., 0.], [1., -1.], [0., 1.]])
    part = circx.chemical_dae(matrix, lambda t, y, p: (k*y[:2], k*y[1:]),
                              jnp.ones(3), equilibrium_reactions=[0, 1],
                              transport=lambda t, y, p: jnp.stack((p, 0., 0.)))
    grid = np.array([0., .003, .07, .2, 1.])
    result = circx.simulate(part.problem, feed, grid=grid, method=circx.BackwardEuler())
    assert result.success
    reduced = np.asarray(part.species_states(result.states))
    generator = np.zeros((4, 4))
    generator[:3, :3] = -k*matrix @ matrix.T
    generator[0, 3] = feed
    full = np.array([(expm(t*generator) @ np.ones(4))[:3] for t in grid])
    # Independently derived scalar solutions for the two exchange modes.
    u = full[:, 0]-full[:, 2]
    v = full[:, 0]-2*full[:, 1]+full[:, 2]
    np.testing.assert_allclose(u, -feed*np.expm1(-k*grid)/k, atol=3e-14)
    np.testing.assert_allclose(v, -feed*np.expm1(-3*k*grid)/(3*k), atol=3e-14)
    np.testing.assert_allclose(reduced.sum(axis=1), 3.+feed*grid, atol=3e-14)
    assert np.max(np.abs(reduced-full)) <= 5*feed/(9*k)+3e-14
