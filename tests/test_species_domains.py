"""Structural checks in species coordinates. No restrictions on general signed dynamics."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import circx as cx
from circx.models import gas_domain

jax.config.update("jax_enable_x64", True)


def test_autocatalysis_rejects_negative_branch_and_refines():
    # A+B -> 2B. The scalar BE equation at kh=2 has a regular root below zero.
    def rates(t, y, k):
        return k * y[:1] * y[1:], jnp.zeros_like(y[:1])

    part = cx.chemical_dae([[-1], [1]], rates, [.99, .01])
    coarse = cx.simulate(part.problem, 2., grid=[0., 1.])
    assert not coarse.success and not coarse.step_success[0]
    assert np.isnan(coarse.states[1]).all()

    def run(k):
        method = cx.BackwardEuler(root_atol=1.e-14, root_rtol=1.e-14)
        out = cx.simulate(part.problem, k, grid=np.linspace(0., 1., 9), method=method)
        return out.states[-1, 1]

    # Differentiate the positive quadratic root, including the previous state.
    b, db = .01, 0.
    for _ in range(8):
        b = 2. * b / (.75 + np.sqrt(.75**2 + b))
        db = (db + b * (1 - b) / 8.) / (.75 + .5 * b)
    value, grad = jax.jit(jax.value_and_grad(run))(2.)
    np.testing.assert_allclose([value, grad, jax.jacfwd(run)(2.)], [b, db, db], atol=1.e-12, rtol=0)


def test_rounded_boundary_source_does_not_license_negative_species():
    def transport(t, y, p):
        return jnp.array([(1 + p)**2 - (1 + 2 * p)])

    part = cx.chemical_dae([[-1]], lambda t, y, p: (6 * y, jnp.zeros_like(y)),
                           [0.], transport=transport)
    method = cx.BackwardEuler(root_atol=1.e-24)
    result = jax.jit(lambda p: cx.simulate(part.problem, p, grid=[0., 1.], method=method))(2.**-53)
    # Algebraic simplification or fused operations may change the sign on a device.
    if result.success:
        assert np.all(np.asarray(result.states) >= 0.)
    else:
        assert np.isnan(result.states[1]).all()


@pytest.mark.parametrize("selection", [{}, {"pssh_species": [1]}, {"equilibrium_reactions": [0]}])
def test_chemical_overdraw_and_explicit_signed_coordinate(selection):
    def rates(t, y, p):
        return y[:1], y[1:2]

    def run(admissible=None):
        part = cx.chemical_dae([[-1], [1], [0]], rates, [1., 1., 0.],
                               transport=lambda t, y, p: jnp.array([0., 0., -2.]),
                               admissible=admissible, **selection)
        out = cx.simulate(part.problem, None, grid=[0., 1.])
        return out.success, part.species_states(out.states)

    ok, y = run()
    assert not ok and np.isnan(y[1]).all()
    ok, y = run(lambda t, u, p: jnp.all(u[:2] >= 0))
    assert ok
    np.testing.assert_allclose(y[1], [1., 1., -2.], atol=2.e-14, rtol=0)


def test_screen_enforces_species_and_occupied_pool_domains():
    matrix = [[-1], [1], [0]]
    law = cx.RouteMassAction(matrix, lambda t, p: ([1.], [1.]), pools=[[0, 0, 1]], capacities=[1.])

    def check(rates, admissible=None):
        _, assess = cx.make_partition_screen(
            matrix, rates, [1., 1., 0.], equilibrium_reactions=[0], state_scales=1.,
            max_accumulation_rate=1., min_chemical_throughput=.01, min_exchange_rate=.01,
            balance_fraction=.1, min_decay_times=1., admissible=admissible,
        )
        states = jnp.array([[1., 1., 0.], [1., 1., -1.], [1., 1., 1.25]])
        return jax.jit(jax.vmap(lambda y: assess(0., y, None, 1.).passed))(states)

    np.testing.assert_array_equal(check(lambda t, y, p: (y[:1], y[1:2])), [True, False, True])
    np.testing.assert_array_equal(check(law, lambda t, y, p: True), [True, False, False])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_negative_subnormal_and_signed_zero_before_projection(dtype):
    matrix = [[-1], [1], [0]]
    law = cx.RouteMassAction(matrix, lambda t, p: ([1.], [1.]))
    tiny = np.nextafter(dtype(0.), dtype(1.))
    states = np.array([[1., 1., c] for c in (-tiny, -0., 0., tiny)], dtype=dtype)

    def checks(y):
        part = cx.chemical_dae(matrix, law, y, equilibrium_reactions=[0])
        return jnp.stack((law.feasible(0., y, None), gas_domain(0., y[1:], {"k": y[:2]}),
                          cx.simulate(part.problem, None, grid=[0.]).success))

    result = jax.jit(jax.vmap(checks))(states)
    np.testing.assert_array_equal(result, np.repeat([[False], [True], [True], [True]], 3, 1))


def test_signed_dynamics_remain_unrestricted():
    def run(q):
        problem = cx.ODEProblem(lambda t, y, p: jnp.stack((-p, y[0])), [0., 0.])
        return cx.simulate(problem, q, grid=[0., .5, 1.]).states[-1]

    # BE applied to x'=-q, y'=x.
    y, dy = jax.jit(lambda q: jax.jvp(run, (q,), (1.,)))(1024.)
    np.testing.assert_allclose(y, [-1024., -768.], atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(dy, [-1., -.75], atol=1.e-12, rtol=0.)
