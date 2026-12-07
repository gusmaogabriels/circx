"""Differentiate the installed CIRCX wheel's backward-Euler solve."""
import numpy as np
import jax
import jax.numpy as jnp
from circx import BackwardEuler, ODEProblem, simulate
from chemistry import feed_values, initial_state, node_rhs


def make_runner(case, t, z, obs_indices, target, sigma, newton_iters=40):
    n = len(z)
    index = tuple(jnp.asarray(axis) for axis in obs_indices.T)
    data = jnp.asarray(target)
    grid = jnp.asarray(t)
    method = BackwardEuler(newton_iters=newton_iters, root_atol=1e-13, root_rtol=1e-12)

    def rhs(time, state, k):
        cells = state.reshape(n, 7)
        feed = feed_values(time, jnp)
        rows = [node_rhs(cells[max(0,i-1)], cells[i], cells[min(n-1,i+1)],
                         feed, k, case, i == 0, i == n-1) for i in range(n)]
        return jnp.stack([jnp.stack(row) for row in rows]).ravel()

    def physical(_time, state, _k):
        surface_total = state.reshape(n, 7)[:, 3:].sum(axis=1)
        return jnp.all(jnp.isfinite(state) & (state >= -1e-9)) & jnp.all(surface_total <= 1+1e-9)

    problem = ODEProblem(rhs=rhs, initial=jnp.asarray(initial_state(case).ravel()), admissible=physical)

    def trajectory(theta):
        return simulate(problem, jnp.exp(theta), grid=grid, method=method)

    def diagnostics(theta):
        sol=trajectory(theta)
        return sol.success, sol.step_success, sol.residual_norm, sol.newton_steps

    check = jax.jit(diagnostics)

    def loss_aux(theta):
        sol = trajectory(theta)
        hist = sol.states.reshape(len(t), n, 7)
        pred = hist[index]
        r = (pred-data)/sigma
        return 0.5*jnp.dot(r,r), (pred, hist)

    def forward(theta):
        loss, (pred,hist) = loss_aux(theta)
        return dict(loss=loss, predicted=pred, history=hist)

    def gradient(theta):
        (loss, (pred,hist)), grad = jax.value_and_grad(loss_aux,has_aux=True)(theta)
        return (grad,pred), (loss,pred,hist,grad)

    def curvature(theta):
        (hess,jac), (loss,pred,hist,grad) = jax.jacfwd(gradient,has_aux=True)(theta)
        jac = jac/sigma
        return dict(loss=loss, predicted=pred, history=hist, gradient=grad, hessian=hess, gn=jac.T@jac)

    compiled = {name:jax.jit(fn) for name,fn in [('objective',forward),('hessian',curvature)]}

    def diagnose(theta):
        success, steps, residuals, corrections = jax.block_until_ready(check(jnp.asarray(theta)))
        good = np.asarray(steps, dtype=bool)
        bad = np.flatnonzero(~good)
        first_bad = None if not len(bad) else int(bad[0])
        return dict(success=bool(success), step_success=good.tolist(),
                    first_failed_endpoint=None if first_bad is None else float(t[first_bad+1]),
                    first_failed_step=None if first_bad is None else first_bad+1,
                    correction_counts=np.asarray(corrections,dtype=int).tolist(),
                    max_scaled_accepted_residual=float(np.max(np.asarray(residuals)[good],initial=0)),
                    correction_budget=newton_iters)

    def run(theta, level='objective', audit=False):
        if audit:
            run.last_diagnostics = diagnose(theta)
            if not run.last_diagnostics['success']:
                raise ArithmeticError(f"Unsuccessful CIRCX step: {run.last_diagnostics}")
        results = jax.block_until_ready(compiled[level](jnp.asarray(theta)))
        out = {name:np.asarray(value).copy() for name,value in results.items()}
        if not all(np.isfinite(value).all() for value in out.values()):
            raise ArithmeticError('CIRCX integration or differentiation failed')
        return out

    run.diagnose = diagnose
    return run
