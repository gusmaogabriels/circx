"""Fixed-grid, fully coupled finite-rate integration with implicit derivatives.

This opt-in baseline uses backward Euler, not adaptive Radau or a chemical
equilibrium approximation. Optional semi-explicit algebraic coordinates share
the implicit endpoint with the differential coordinates. Time refinement and
independent derivative checks are required to establish accuracy for an application.
"""

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from circx.core.solvers.feasible_root import _solve_with_diagnostics, _validate_iterations, feasible_root
from circx.core.solvers.implicit_root import implicit_root
from circx.core.solvers.equilibrate import linear, scaling_policy


class FiniteRateResult(NamedTuple):
    """Complete requested history and stopped per-step diagnostics.

    ``states`` has one row per grid point, ordered differential then algebraic
    when both blocks are present. The remaining history arrays
    have ``len(ts)-1`` entries. ``step_success`` is false at a failed step and
    throughout its unattempted suffix; ``success`` also checks the initial
    inputs. Accepted prefix values remain available after a later failure.
    ``residual_norm`` is the scaled backward-Euler algebraic defect, not an
    estimate of temporal error. ``newton_steps`` counts logical corrections;
    a vectorized inactive lane may still consume arithmetic work.
    """

    ts: object
    states: object
    step_success: object
    success: object
    residual_norm: object
    newton_steps: object


def _predicate(value):
    value = jnp.asarray(value)
    if value.shape != () or value.dtype != jnp.dtype('bool'):
        raise TypeError('admissible must return one scalar Boolean per history')
    return value


def _regular(matrix):
    # LU detects a zero computed pivot without imposing a problem-dependent
    # condition threshold. This acceptance gate has no derivative.
    sign, logabsdet = jnp.linalg.slogdet(jax.lax.stop_gradient(matrix))
    return jnp.all(jnp.isfinite(matrix)) & (sign != 0) & jnp.isfinite(logabsdet)


def _floating_dependencies(tree, dtype):
    """Zero-valued dependency with a live derivative for failure signalling.

    An invalid initial grid can skip every root. Without an explicit
    dependency, AD of its constant NaN result with respect to parameters can
    report zero. This expression is zero at finite inputs; multiplying it by
    the stopped failure marker below invalidates those derivatives as well.
    """
    result = jnp.zeros((), dtype=dtype)
    for leaf in jax.tree_util.tree_leaves(tree):
        array = jnp.asarray(leaf)
        if jnp.issubdtype(array.dtype, jnp.inexact):
            if jnp.issubdtype(array.dtype, jnp.complexfloating):
                raise TypeError('finite-rate integration requires real parameters')
            result = result + jnp.sum(array - jax.lax.stop_gradient(array)).astype(dtype)
    return result


def _finite_tree(tree):
    finite = jnp.array(True)
    for leaf in jax.tree_util.tree_leaves(tree):
        finite = finite & jnp.all(jnp.isfinite(jnp.asarray(leaf)))
    return finite


class _Elimination(NamedTuple):
    """Static partition plan. The full DAE remains the acceptance and tangent operator."""

    size: int
    lift: Callable
    start: Callable


def _condensed_jacobian(defect, u):
    """Keep two independent tangent columns out of tiny batched products."""
    if u.size != 2:
        return jax.jacfwd(defect)(u)
    _, apply = jax.linearize(defect, u)
    e0, e1 = jnp.eye(2, dtype=u.dtype)
    return jnp.stack((apply(e0), apply(e1)), axis=1)


def _condensed_correction(matrix, rhs):
    """Pivot a two-variable Newton proposal. The full DAE owns acceptance and AD."""
    if matrix.shape != (2, 2):
        return jnp.linalg.solve(matrix, rhs)
    swap = jnp.abs(matrix[1, 0]) > jnp.abs(matrix[0, 0])
    (a, b), (c, d) = jnp.where(swap, matrix[::-1], matrix)
    u, v = jnp.where(swap, rhs[::-1], rhs)
    info = jnp.finfo(matrix.dtype)
    # Avoid division by an unusable pivot even in an inactive vmap lane.
    first_ok = (jnp.abs(a) >= info.tiny) & jnp.isfinite(a)
    a0 = jnp.where(first_ok, a, 1.)
    multiplier = c / a0
    pivot = d - multiplier * b
    floor = jnp.maximum(info.tiny, 32 * info.eps * jnp.max(jnp.abs(matrix)))
    safe = first_ok & (jnp.abs(a) >= floor) & (jnp.abs(pivot) >= floor)
    y = (v - multiplier * u) / jnp.where(safe, pivot, 1.)
    x = (u - b * y) / a0
    step = jnp.stack((x, y))
    use = safe & jnp.all(jnp.isfinite(step)) & jnp.isfinite(pivot)
    return jax.lax.cond(use, lambda: step, lambda: jnp.linalg.solve(matrix, rhs))


def _condensed_root(residual, previous, scales, feasible, iterations, nx, elimination, t0, t, p):
    """Solve the smaller candidate system, then gate and differentiate the original one."""
    _validate_iterations(previous, iterations)
    nr, lift, start = elimination

    def solve(seed):
        def evaluate(u):
            x = u[:nx]
            def constraint(z):
                return residual(jnp.concatenate((x, z)))[nx:]
            z, closure = lift(t, x, p, u[nx:], constraint)
            state = jnp.concatenate((x, z))
            return jnp.concatenate((residual(state)[:nx], closure)), state

        # Avoid a dense coverage reconstruction for every damped trial. On
        # the first invalid or non-improving iterate resume the coupled method
        # from its original seed, with the original damping and bounds.
        bounds = jnp.concatenate((scales[:nx], jnp.full(nr, jnp.min(scales[nx:]))))
        def trial(u, steps, last):
            defect, state = evaluate(u)
            score = jnp.max(jnp.abs(defect / bounds))
            viable = jnp.all(jnp.isfinite(state)) & feasible(state) & (score < last)
            return u, steps, state, defect, score, viable

        def improve(carry):
            u, steps, _, defect, score, _ = carry
            jac = _condensed_jacobian(lambda v: evaluate(v)[0], u)
            return trial(u - _condensed_correction(jac, defect), steps+1, score)

        u0 = jnp.concatenate((seed[:nx], start(t0, seed, p)))
        initial = trial(u0, jnp.array(0, jnp.int32), jnp.inf)
        _, count, state, _, score, viable = jax.lax.while_loop(
            lambda c: c[5] & (c[4] > 1) & (c[1] < iterations), improve, initial)
        steps = count.astype(seed.dtype)
        good = viable & (score <= 1) & jnp.all(jnp.abs(residual(state)) <= scales)

        def fallback():
            value, extra = _solve_with_diagnostics(residual, seed, scales, feasible, iterations, True)
            return value, steps + extra["newton_steps"]

        return jax.lax.cond(good, lambda: (state, steps), fallback)

    value, steps = implicit_root(residual, previous, solve, lambda x, r: scales, has_aux=True)
    return value, {"newton_steps": steps}


def finite_rate_integrate(rhs, admissible, ts, y0, parameters, *,
                          newton_iters=12, root_atol=1e-10, root_rtol=1e-8,
                          constraint=None, algebraic_initial=None, constraint_atol=1e-10,
                          elimination=None, scaling=None):
    """Integrate all dynamic balances on a strictly increasing supplied grid.

    ``rhs(t, state, parameters)`` returns a flat vector with the state's shape
    and dtype. ``admissible(t, state, parameters)`` returns a scalar Boolean.
    Both must be pure JAX-compatible callbacks; parameters can be any real
    array PyTree. Temperature, inlet, transport and kinetic dependencies belong
    in those callbacks and remain live to differentiation. No parameter basis,
    equilibrium relation, species clipping or reaction partition is imposed.

    For a semi-explicit DAE, supply both constraint and algebraic_initial.
    The three callbacks receive (t, x, z, parameters), with x initially y0.
    Endpoints solve [x-x_prev-h*rhs, constraint] in concatenated [x,z].
    A finite, strictly positive constraint_atol bounds each algebraic row in
    its own units, including at initialization. Supply consistent initial
    data and a regular branch. The algebraic block and discrete step Jacobian
    are checked for numerical singularity on that branch. A static elimination
    plan allows one reduced attempt before the coupled solve. Each receives
    the stated Newton budget and the reported correction count sums both.

    For an ODE, a step solves ``y_next - y_prev - h*rhs(t_next,y_next,parameters) = 0``
    with the canonical feasible damped Newton root. Its fixed residual bounds
    are ``root_atol + root_rtol*abs(y_prev)``; scalar or state-shaped bounds are
    supported. These are algebraic root tolerances, NOT trajectory-error
    tolerances. Backward Euler is first order and the user must refine ``ts``.
    Include all known forcing breakpoints; this function neither discovers
    discontinuities nor differentiates moving events or active-set changes.

    ``newton_iters`` is a nonnegative static correction budget. A zero budget
    accepts only an already-converged feasible seed. Early stopping skips
    corrections after the complete root gate passes. Newton trial residuals
    can be evaluated outside the admissible domain before rejection; the RHS
    must permit such evaluations without Python exceptions.

    Failed roots, invalid grids, nonfinite inputs or invalid initial states
    set ``success=False``. A failed endpoint and all subsequent states are
    NaN; no failed iterate is accepted and no suffix step is resumed. Invalid
    rows also have nonfinite derivatives, including when no root was attempted.
    Root diagnostics are stopped. Differentiate the states projection, not a
    result PyTree containing Boolean status leaves. A reverse pass through a
    failed root can contaminate earlier cotangents even when its output has
    zero weight; to differentiate a successful prefix, solve that prefix alone.

    The compiled scan body has size independent of the grid length. This is
    sequential integration, not time parallelism. Implicit differentiation of
    accepted regular roots supports JVP/VJP through the complete scan, including
    y0, parameters and smooth changes to ts. The current root uses dense coupled
    linear algebra; sparse stage operators and an adaptive controller are not
    implemented here.
    """
    if not callable(rhs) or not callable(admissible):
        raise TypeError('rhs and admissible must be callable')
    y0 = jnp.asarray(y0)
    if y0.ndim != 1 or y0.size == 0:
        raise ValueError('y0 must be a nonempty flat state vector')
    if y0.dtype not in (jnp.dtype('float32'), jnp.dtype('float64')):
        raise TypeError('y0 must have float32 or float64 dtype')
    nx = y0.size
    x_shape = y0.shape
    if (constraint is None) != (algebraic_initial is None):
        raise ValueError('supply constraint and algebraic_initial together')
    if constraint is not None:
        if not callable(constraint):
            raise TypeError('constraint must be callable')
        z0 = jnp.asarray(algebraic_initial)
        if z0.ndim != 1 or z0.size == 0:
            raise ValueError('algebraic_initial must be a nonempty flat vector')
        if z0.dtype != y0.dtype:
            raise TypeError('initial_x and initial_z must have the same floating dtype')
        y0 = jnp.concatenate((y0, z0))
    ts = jnp.asarray(ts, dtype=y0.dtype)
    if ts.ndim != 1 or ts.size == 0:
        raise ValueError('ts must be a nonempty time vector')
    atol = jnp.broadcast_to(jnp.asarray(root_atol, dtype=y0.dtype), x_shape)
    rtol = jnp.broadcast_to(jnp.asarray(root_rtol, dtype=y0.dtype), x_shape)
    if constraint is not None:
        g_atol = jnp.broadcast_to(jnp.asarray(constraint_atol, dtype=y0.dtype), z0.shape)
        atol = jnp.concatenate((atol, g_atol))
        rtol = jnp.concatenate((rtol, jnp.zeros_like(g_atol)))

    policy = scaling_policy(scaling, y0, elimination)
    if policy is not None:
        _validate_iterations(y0, newton_iters)

    def evaluate(callback, t, state):
        if constraint is None:
            return callback(t, state, parameters)
        return callback(t, state[:nx], state[nx:], parameters)

    def checked_vector(callback, t, state, shape, name):
        value = jnp.asarray(evaluate(callback, t, state))
        if value.shape != shape or value.dtype != y0.dtype:
            raise TypeError(f'{name} must preserve its state vector shape and dtype')
        return value

    def algebraic(t, state):
        return checked_vector(constraint, t, state, z0.shape, 'constraint')

    valid_bounds = (jnp.all(jnp.isfinite(atol)) & jnp.all(jnp.isfinite(rtol))
                    & jnp.all(atol >= 0) & jnp.all(rtol >= 0)
                    & jnp.all(atol + rtol*jnp.abs(y0) > 0))
    valid_grid = jnp.all(jnp.isfinite(ts)) & jnp.all(jnp.diff(ts) > 0)
    valid_initial = (valid_grid & valid_bounds & _finite_tree(parameters)
                     & jnp.all(jnp.isfinite(y0))
                     & _predicate(evaluate(admissible, ts[0], y0)))
    if constraint is not None:
        def initial_constraint(z):
            return algebraic(ts[0], jnp.concatenate((y0[:nx], z)))
        initial_defect = initial_constraint(z0)
        valid_initial = (valid_initial & jnp.all(jnp.abs(initial_defect) <= g_atol)
                         & _regular(jax.jacfwd(initial_constraint)(z0)))
    initial = jnp.where(valid_initial, y0, jnp.full_like(y0, jnp.nan))

    def step(carry, times):
        previous, alive = carry
        t0, t1 = times

        def attempt(_):
            scales = atol + rtol*jnp.abs(previous)
            def residual(state):
                rate = checked_vector(rhs, t1, state, x_shape, 'rhs')
                balance = state[:nx] - previous[:nx] - (t1-t0)*rate
                if constraint is None:
                    return balance
                return jnp.concatenate((balance, algebraic(t1, state)))

            feasible = lambda state: _predicate(evaluate(admissible, t1, state))
            if elimination is not None and newton_iters:
                value, info = _condensed_root(
                    residual, previous, scales, feasible, newton_iters, nx, elimination, t0, t1, parameters)
            elif policy is not None:
                def solve_linear(matrix, rhs):
                    return linear(matrix, rhs, scales, policy)

                def solve(seed):
                    return _solve_with_diagnostics(
                        residual, seed, scales, feasible, newton_iters, True, solve_linear)

                value, info = implicit_root(
                    residual, previous, solve, lambda x, r: scales, has_aux=True,
                    exact_jacobian=jax.jacfwd(residual), linear_solve=solve_linear)
            else:
                value, info = feasible_root(
                    residual, previous, scales, feasible, iterations=newton_iters,
                    has_aux=True, early_stop=True)
            accepted = jnp.all(jnp.isfinite(value)) & feasible(value)
            if constraint is not None:
                jacobian = jax.jacfwd(residual)(value)
                accepted = accepted & _regular(jacobian[nx:, nx:]) & _regular(jacobian)
            value = jnp.where(accepted, value, jnp.full_like(value, jnp.nan))
            defect = jnp.max(jnp.abs(residual(value)/scales))
            return value, accepted, defect, info['newton_steps']

        def skipped(_):
            return (jnp.full_like(previous, jnp.nan), jnp.array(False),
                    jnp.asarray(jnp.nan, dtype=y0.dtype),
                    jnp.zeros((), dtype=y0.dtype))

        value, accepted, defect, corrections = jax.lax.cond(
            alive, attempt, skipped, operand=None)
        accepted = alive & accepted
        return (value, accepted), (value, accepted, defect, corrections)

    (_, final_success), (tail, steps, defects, corrections) = jax.lax.scan(
        step, (initial, valid_initial), (ts[:-1], ts[1:]))
    states = jnp.concatenate((initial[None, :], tail), axis=0)
    sample_success = jnp.concatenate((valid_initial[None], steps))
    # Preserve accepted prefix values. The extra zero-valued dependency makes
    # an invalid skipped branch fail AD rather than quietly returning finite
    # zero derivatives of a constant NaN placeholder.
    dependency = _floating_dependencies((ts, y0, parameters), y0.dtype)
    marker = jax.lax.stop_gradient(jnp.where(
        sample_success, jnp.zeros_like(ts), jnp.full_like(ts, jnp.nan)))
    states = states + marker[:, None]*dependency
    diagnostics = jax.tree_util.tree_map(
        jax.lax.stop_gradient, (steps, final_success, defects, corrections))
    return FiniteRateResult(ts, states, *diagnostics)


def finite_rate_ensemble(rhs, admissible, ts, y0, parameters, *,
                         in_axes=(None, 0, 0), **options):
    """Map complete independent histories; return a batched result PyTree.

    ``in_axes`` applies to ``(ts, y0, parameters)`` exactly as in ``jax.vmap``.
    The default shares the time grid and maps initial states and parameter
    leaves over axis zero. Parameter PyTree axis specifications and per-case
    grids are supported. All lanes must have compatible static shapes; use
    separate calls/workers for unequal sizes rather than padding a long solve.
    Vectorization is not a claim of physical CPU parallelism or acceleration.
    """
    solve = lambda times, initial, args: finite_rate_integrate(
        rhs, admissible, times, initial, args, **options)
    return jax.vmap(solve, in_axes=in_axes)(ts, y0, parameters)
