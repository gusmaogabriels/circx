import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx import BackwardEuler, DAEProblem, ODEProblem, chemical_dae, make_manifold_stepper


jax.config.update("jax_enable_x64", True)
pytestmark = pytest.mark.verification
METHOD = BackwardEuler(root_atol=2e-13, root_rtol=2e-13, constraint_atol=2e-13)


def moving_pair(budget=100, loop="while"):
    part = chemical_dae([[-1], [1]], lambda t,y,p: ((1+p*t*t)*y[:1], y[1:]),
                        jnp.ones(2), equilibrium_reactions=[0])
    return make_manifold_stepper(part, METHOD, max_attempts=budget, loop=loop)


@pytest.mark.gradient
def test_compiled_moving_equilibrium_and_independent_histories():
    advance = moving_pair()
    times = jnp.array([0., .5, 1.])
    def run(p):
        return advance(p, times, 1., .1)
    params = jnp.array([1., 2.])
    batch = jax.jit(jax.vmap(run))(params)
    assert np.all(batch.success) and np.all(batch.rejected.sum(1) > 0)
    assert np.max(batch.max_ratio) <= 1+1e-10
    for i, p in enumerate(params):
        scalar = run(p)
        np.testing.assert_array_equal(batch.accepted[i], scalar.accepted)
        a = 2/(2+p*times**2)
        np.testing.assert_allclose(batch.states[i], np.stack((a, 2-a), axis=1), atol=4e-13, rtol=0)
        derivative = jax.jvp(lambda k: run(k).states, (p,), (jnp.ones_like(p),))[1]
        da = -2*times**2/(2+p*times**2)**2
        np.testing.assert_allclose(derivative, np.stack((da,-da),axis=1), atol=3e-12, rtol=0)


@pytest.mark.parametrize("loop", ["while", "bounded"])
def test_exhausted_budget_keeps_prefix_and_masks_suffix(loop):
    advance = moving_pair(1, loop)
    times = jnp.array([0., .05, .8, 1.])
    def run(p):
        return advance(p, times, .1, .1)
    out = run(jnp.array(1.))
    assert not out.success and np.all(np.isfinite(out.states[:2]))
    assert np.all(np.isnan(out.states[2:]))
    np.testing.assert_array_equal(out.accepted, [1,1,0])
    deriv = jax.jvp(lambda p:run(p).states, (1.,), (1.,))[1]
    assert np.all(np.isfinite(deriv[:2])) and np.all(np.isnan(deriv[2:]))


def test_invalid_initial_or_limits_skip_all_steps():
    advance = moving_pair()
    for clocks, cap in [([0., 0.], .1), ([0., 1.], .0), ([1., 2.], .1)]:
        out = advance(1., jnp.array(clocks), .1, cap)
        assert not out.success and np.all(np.isnan(out.states))
        assert out.accepted.sum() + out.rejected.sum() == 0


@pytest.mark.gradient
def test_bounded_idle_slots_and_reverse_gradient():
    times = jnp.array([0., .5, 1.])
    p = 1.3
    def run(solver, k):
        return solver(k, times, 1., .1)
    dynamic = run(moving_pair(), p)
    assert dynamic.success and dynamic.rejected.sum() > 0
    minimum = int(jnp.max(dynamic.accepted + dynamic.rejected))
    for budget in (minimum, 4*minimum):
        solver = moving_pair(budget, "bounded")
        out = run(solver, p)
        for actual, expected in zip(out, dynamic):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14)
        gradient = jax.jit(jax.grad(lambda k: run(solver, k).states[1:, 0].sum()))(p)
        expected = (-2*times[1:]**2/(2+p*times[1:]**2)**2).sum()
        np.testing.assert_allclose(gradient, expected, atol=3e-12, rtol=0)


@pytest.mark.gradient
def test_reverse_after_recoverable_newton_failure():
    # One Newton correction fails on a long step of y'=-k*y^2. Halving
    # recovers. The failed root has no influence on this retry's length.
    part = chemical_dae([[-1]], lambda t,y,p: (p*y**2, jnp.zeros_like(y)), jnp.ones(1))
    method = BackwardEuler(newton_iters=1, root_atol=1e-5, root_rtol=1e-5)
    solver = make_manifold_stepper(part, method, max_attempts=128, loop="bounded")
    def solve(k):
        return solver(k, jnp.array([0., .5]), .5, 2.)
    def loss(k):
        return solve(k).states[-1, 0]
    k, h = 1., 1e-5
    out = solve(k)
    assert out.success and out.rejected.sum() > 0
    for trial in (k-h, k+h):
        np.testing.assert_array_equal(solve(trial).rejected, out.rejected)
    expected = (loss(k+h)-loss(k-h))/(2*h)
    grad = jax.jit(jax.grad(loss))(k)
    # The solver differentiates the exact residual at approximate endpoints.
    np.testing.assert_allclose(grad, expected, rtol=.002, atol=1e-8)


@pytest.mark.gradient
def test_batched_bounded_trajectories_finish_in_different_slots():
    solver = moving_pair(32, "bounded")
    p = jnp.array([.7, 2.])
    times = jnp.array([0., .5, 1.])
    def objective(k):
        out = solver(k, times, 1., .1)
        return out.states[-1, 0], (out.success, out.accepted)
    ((value, (ok, steps)), grad) = jax.jit(
        jax.vmap(jax.value_and_grad(objective, has_aux=True)))(p)
    assert np.all(ok) and np.any(steps[0] != steps[1])
    np.testing.assert_allclose(value, 2/(2+p), atol=3e-13, rtol=0)
    np.testing.assert_allclose(grad, -2/(2+p)**2, atol=3e-12, rtol=0)


@pytest.mark.parametrize("algebraic", [False, True])
@pytest.mark.parametrize("loop", ["while", "bounded"])
def test_public_stepper_uses_native_coordinates_and_cap(loop, algebraic):
    # Constant feed accumulates as x = k*t. A moving algebraic branch z = x+t
    # must also limit the time step. No stoichiometric adapter is needed.
    def feed(t, x, p):
        return jnp.full_like(x, p)
    if algebraic:
        problem = DAEProblem(lambda t,x,z,p: feed(t,x,p), lambda t,x,z,p: z-x-t,
                             [0.], [0.])
    else:
        problem = ODEProblem(feed, [0.])
    solve = make_manifold_stepper(problem, METHOD, loop=loop, max_attempts=32)
    times = jnp.array([0., .2, .5])
    limits = jnp.array([.12, .04]) if algebraic else .12
    def run(k):
        return solve(k, times, 1., limits)
    result = run(.6)
    assert result.success and np.max(result.max_ratio) <= 1+1e-10
    expected = np.column_stack((.6*times, 1.6*times)) if algebraic else .6*times[:, None]
    np.testing.assert_allclose(result.states, expected, rtol=0, atol=4e-13)
    if algebraic:
        assert result.accepted.sum() >= 20
    terminal = lambda k: run(k).states[-1, -1]
    derivative = (jax.grad(terminal)(.6) if loop == "bounded"
                  else jax.jvp(terminal, (.6,), (1.,))[1])
    np.testing.assert_allclose(derivative, .5, rtol=0, atol=3e-12)
