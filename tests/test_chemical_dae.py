"""Selected balances and reversible exchange against analytic, full-history controls."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx


jax.config.update("jax_enable_x64", True)
pytestmark = pytest.mark.verification
METHOD = circx.BackwardEuler(root_atol=2e-13, root_rtol=2e-13, constraint_atol=2e-13)
GRID = np.array([0., .02, .08, .21, .4, .8])
M = np.array([[-1., 0.], [1., -1.], [0., 1.]])


def rates(t, y, k):
    return jnp.stack((6*y[0], k*y[1])), jnp.array([3*y[1], 0.])


def history(part, k):
    result = circx.simulate(part.problem, k, grid=GRID, method=METHOD)
    assert bool(result.success)
    return np.asarray(part.species_states(result.states))


@pytest.mark.parametrize("mode", ["full", "pssh", "equilibrium", "both"])
def test_species_history_for_selected_balances(mode):
    # A <=> B -> C. B accumulation is omitted only in the PSSH cases.
    pssh = mode in ("pssh", "both")
    qe = mode in ("equilibrium", "both")
    k = 1.5
    b0 = 6/(3+k) if mode == "pssh" else 2.
    part = circx.chemical_dae(M, rates, jnp.array([1., b0, 0.]),
                              pssh_species=[1] if pssh else [],
                              equilibrium_reactions=[0] if qe else [])
    values = history(part, k)
    if mode == "full":
        rhs = np.array([[-6., 3., 0.], [6., -3-k, 0.], [0., k, 0.]])
        expected = [np.array([1., b0, 0.])]
        for h in np.diff(GRID):
            expected.append(np.linalg.solve(np.eye(3)-h*rhs, expected[-1]))
    else:
        ratio = b0
        storage = 1. if pssh else 1.+ratio
        a = np.r_[1., np.cumprod(1/(1+np.diff(GRID)*k*ratio/storage))]
        expected = np.column_stack((a, ratio*a, storage*(1-a)))
    np.testing.assert_allclose(values, expected, rtol=0, atol=3e-13)


@pytest.mark.gradient
def test_equilibrium_inventory_flow_and_parameter_sensitivity():
    # After a feed switch A enters, A/B leave in their current proportions.
    # At each step total' = feed-total. B/A = K. This tests the exchange
    # needed to follow a moving equilibrium as well as live initialization.
    def run(K):
        part = circx.chemical_dae(
            [[-1], [1]], lambda t, y, p: (p*y[:1], y[1:]),
            jnp.stack((1/(1+K), K/(1+K))), equilibrium_reactions=[0],
            transport=lambda t, y, p: jnp.array([2+t, 0.])-y)
        out = circx.simulate(part.problem, K, grid=GRID, method=METHOD)
        return part.species_states(out.states)
    total = [1.]
    for t, h in zip(GRID[1:], np.diff(GRID)):
        total.append((total[-1]+h*(2+t))/(1+h))
    total = np.asarray(total)
    k = jnp.asarray(2.)
    np.testing.assert_allclose(run(k), total[:, None]*[1/3, 2/3], atol=2e-13)
    expected = total[:, None]*np.array([-1., 1.])/9
    np.testing.assert_allclose(jax.jacfwd(run)(k), expected, atol=3e-12)
    np.testing.assert_allclose(jax.grad(lambda p: run(p)[-1, 1])(k), expected[-1, 1],
                               atol=3e-12)


def test_independent_pssh_and_equilibrium_constraints_with_shared_transport():
    # Both algebraic equations survive when the QE pair does not involve C.
    matrix = [[-1, 0], [1, 0], [0, -1]]
    def flow(t, y, k):
        return jnp.array([1., 0., y[0]])
    part = circx.chemical_dae(matrix, lambda t,y,k: (y[jnp.array([0,2])], jnp.array([y[1], 0.])),
                              jnp.array([1., 1., 1.]), equilibrium_reactions=[0],
                              pssh_species=[2], transport=flow)
    np.testing.assert_allclose(history(part, 1.), np.tile(1+GRID[:,None]/2, (1,3)), atol=3e-13)


def test_constraint_consistency_and_physical_domain_in_species_order():
    part = circx.chemical_dae(M, rates, jnp.array([1., 0., 0.]), equilibrium_reactions=[0])
    assert not circx.simulate(part.problem, 1., grid=[0.]).success
    part = circx.chemical_dae(M, rates, jnp.array([1., 2., 0.]), equilibrium_reactions=[0],
                              admissible=lambda t, y, k: (y[0] > 0) & (y[2] < .1))
    result = circx.simulate(part.problem, 1., grid=GRID, method=METHOD)
    assert not result.success and result.step_success[0]


def test_two_coupled_equilibria_share_species_and_preserve_total_inventory():
    # A <=> B <=> C. Feeding A changes the common pool while B=2A and C=3B.
    def exchange(t, y, p):
        return jnp.array([2*y[0], 3*y[1]]), y[1:]
    part = circx.chemical_dae(M, exchange, jnp.array([1., 2., 6.]),
                              equilibrium_reactions=[0, 1],
                              transport=lambda t, y, p: jnp.array([1., 0., 0.]))
    np.testing.assert_allclose(history(part, None), (1+GRID[:,None]/9)*[1.,2.,6.],
                               rtol=0, atol=3e-13)


@pytest.mark.parametrize("mode", ["full", "pssh", "equilibrium", "both"])
def test_physical_tangent_includes_moving_equilibrium_and_transport(mode):
    # A <=> B, v_f=(1+t)A and v_r=B. B drains at q*B and A
    # receives u mol/s. At t=1, test the physical, not SVD-coordinate, tangent.
    t, q, u = 1., .5, .3
    pssh = mode in ("pssh", "both")
    qe = mode in ("equilibrium", "both")
    ratio = 2/(1+q) if mode == "pssh" else 2.
    y = jnp.array([1.,ratio])
    part = circx.chemical_dae([[-1.],[1.]], lambda t,y,p: ((1+t)*y[:1],y[1:]), y,
                              pssh_species=[1] if pssh else [], equilibrium_reactions=[0] if qe else [],
                              transport=lambda t,y,p: jnp.stack((p,-q*y[1])))
    direction = part.species_velocity(t, part.species_basis.T @ y, u)
    if mode == "full":
        expected = [u,-q*ratio]
    else:
        ratio_prime = 1/(1+q) if mode == "pssh" else 1.
        da = u-q*ratio if pssh else (u-q*ratio-ratio_prime)/(1+ratio)
        expected = [da, ratio_prime+ratio*da]
    np.testing.assert_allclose(direction, expected, rtol=0, atol=2e-14)


@pytest.mark.parametrize(("matrix", "selection"), [
    (M, {"pssh_species": [True]}), (M, {"pssh_species": [7]}),
    (M, {"equilibrium_reactions": [0, 0]}), (M, {"pssh_species": [0,1,2]}),
    ([[1, -1], [-1, 1], [0, 0]], {"equilibrium_reactions": [0,1]}),
    ([[0], [0], [0]], {"equilibrium_reactions": [0]})])
def test_rejects_invalid_partitions(matrix, selection):
    with pytest.raises(ValueError):
        circx.chemical_dae(matrix, rates, jnp.ones(3), **selection)
