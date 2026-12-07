"""First-order, sampled, frozen-controller QB discrete pullback.

The default QB forward sensitivity implementation does not use this module.
The default storage tapes accepted stage roots. Opt-in recomputation retains
accepted states and geometry instead, replaying only their original numerical
stage solves. Both pullbacks use exact residuals, not the simplified-Newton
iteration matrix or a continuous adjoint. No parameter Jacobian, stage factors,
or dense stage matrices are stored in either tape.

Incomplete/invalid trajectories have no adjoint contract here: a nonzero output
cotangent returns NaNs. A zero cotangent returns zero, allowing explicitly masked
failed ensemble lanes. This differs deliberately from the default forward
path's ability to differentiate a valid prefix. Higher reverse derivatives and
forward AD through the custom-VJP entry point are not supported.
"""
from math import prod
from numbers import Integral

import jax
import jax.numpy as jnp
from jax import lax
from jax.custom_batching import custom_vmap

from circx.core.solvers.dense_linear import dense_solve
from circx.core.solvers.implicit_root import _closure_convert_all
from circx.core.solvers.stage_operator import StageChainOperator
from circx.mkm.reactors._qb_replay_roundoff import sample_replay_consistent


def validate_tape(capacity, n, stages, budget, *, storage='stages'):
    """Bound allocated tape, including unused slots; outputs/scratch are extra."""
    for name, value in (('max_steps', capacity), ('adjoint_tape_bytes', budget)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(name + ' must be a positive integer for discrete_vjp')
    # float64 state, stage slopes, time, proposal; two int64 indices; bool flag.
    if storage not in ('stages', 'recompute'):
        raise ValueError('adjoint_stage_storage must be "stages" or "recompute"')
    required = int(capacity) * (8 * (n + stages*n + 4) + 1)
    if storage == 'recompute':
        required = int(capacity) * (8 * (n + 4) + 1)
    if required > budget:
        raise ValueError(f'discrete_vjp tape needs {required} bytes, budget is {budget}')
    return required


def empty_tape(capacity, n, stages, *, storage='stages'):
    if storage == 'recompute':
        return dict(u=jnp.zeros((capacity, n), dtype=jnp.float64),
            t=jnp.zeros((capacity,), dtype=jnp.float64),
            proposal=jnp.zeros((capacity,), dtype=jnp.float64),
            first_trial=jnp.zeros((capacity,), dtype=bool),
            sample_start=jnp.zeros((capacity,), dtype=jnp.int64),
            sample_end=jnp.zeros((capacity,), dtype=jnp.int64))
    if storage != 'stages':
        raise ValueError('adjoint_stage_storage must be "stages" or "recompute"')
    return dict(u=jnp.zeros((capacity, n), dtype=jnp.float64),
        t=jnp.zeros((capacity,), dtype=jnp.float64),
        proposal=jnp.zeros((capacity,), dtype=jnp.float64),
        first_trial=jnp.zeros((capacity,), dtype=bool),
        stages=jnp.zeros((capacity, stages, n), dtype=jnp.float64),
        sample_start=jnp.zeros((capacity,), dtype=jnp.int64),
        sample_end=jnp.zeros((capacity,), dtype=jnp.int64))


def _zero(value):
    dtype = value.dtype if jnp.issubdtype(value.dtype, jnp.inexact) else jax.dtypes.float0
    return jnp.zeros(value.shape, dtype=dtype)


def _add(left, right):
    return jax.tree_util.tree_map(
        lambda x, y: x if x.dtype == jax.dtypes.float0 else x+y, left, right)


def _broadcast(size, flags, values):
    # JAX's rule uses an outer argument sequence; do not require that sequence
    # to have the same list/tuple container type as our explicit arguments.
    return tuple(jax.tree_util.tree_map(
        lambda mapped, value: value if mapped else jnp.broadcast_to(value, (size,)+value.shape),
        flag, value) for flag, value in zip(flags, values))


def _flatten_batch(values, shape):
    return jax.tree_util.tree_map(
        lambda value: value.reshape((prod(shape),)+value.shape[len(shape):]), values)


def _restore_batch(values, shape):
    return jax.tree_util.tree_map(lambda value: value.reshape(shape+value.shape[1:]), values)


def make_discrete_solve(recorded_solve, f, *, n, tableau, weights, rich_denom,
                        mode, dense_coefficients, output_times, h_min,
                        step_boundaries, stage_linear_solve, stage_linear_layout,
                        stage_rhs, stage_tangent_batch_size, tape_bytes, tape_budget,
                        stage_storage='stages', stage_replay=None):
    """Wrap the unchanged recorded primal; every differentiated closure is explicit."""
    if stage_storage not in ('stages', 'recompute'):
        raise ValueError('unknown adjoint stage storage')
    recompute = stage_storage == 'recompute'
    if recompute and stage_replay is None:
        raise ValueError('recompute requires the original numerical stage callback')
    s = tableau.shape[0]

    def geometry(t, tf, proposal, floor, boundaries):
        # Keep the exact forward min/max/equality expressions, including ties.
        step_end = tf
        if boundaries is not None:
            index = jnp.searchsorted(boundaries, t, side='right')
            boundary = boundaries[jnp.minimum(index, len(boundaries)-1)]
            step_end = jnp.minimum(tf, jnp.where(index < len(boundaries), boundary, tf))
        width = jnp.minimum(jnp.maximum(proposal, floor), step_end-t)
        endpoint = jnp.where(width == step_end-t, step_end, t+width)
        return width, endpoint

    def algebra(u, h, stages, coefficients):
        _, b, dense, _, _ = coefficients
        if mode == 'doubling':
            full, first, second = stages.reshape(3, s, n)
            u_full = u + h*(b @ full)
            u_first = u + (.5*h)*(b @ first)
            u_half = u_first + (.5*h)*(b @ second)
            endpoint = u_half - (u_full-u_half)/rich_denom
        else:
            endpoint = u + h*(b @ stages)
        return endpoint, h*(dense @ stages)

    @jax.jit
    def solve(u0, t0, tf, h0):
        inputs = (jnp.asarray(u0, dtype=jnp.float64), jnp.asarray(t0, dtype=jnp.float64),
                  jnp.asarray(tf, dtype=jnp.float64), jnp.asarray(h0, dtype=jnp.float64),
                  jnp.asarray(h_min, dtype=jnp.float64))
        physical, physical_args = _closure_convert_all(f, inputs[0])
        primal, primal_args = _closure_convert_all(recorded_solve, *inputs[:4])
        physical_args, primal_args = tuple(physical_args), tuple(primal_args)
        if recompute:
            replay, replay_args = _closure_convert_all(stage_replay, inputs[0], inputs[3])
            primal_args = (primal_args, tuple(replay_args))
        if stage_linear_solve is None:
            tangent_solve, solver_args = dense_solve, ()
        else:
            tangent_solve, solver_args = _closure_convert_all(stage_linear_solve,
                jnp.eye(s*n, dtype=jnp.float64), jnp.ones((s*n,), dtype=jnp.float64))
            solver_args = tuple(solver_args)
        # These are fixed factory data, but can be outer-trace arrays. Pass
        # them explicitly too; h_min separately remains a live mathematical input.
        solve_args = (solver_args, (tableau, weights, dense_coefficients,
                                   output_times, step_boundaries))

        def run_one(data):
            args, constants = data
            if recompute:
                constants = constants[0]
            return primal(*args[:4], *constants)

        @custom_vmap
        def run_recorded(batch_token, data):
            shape = batch_token.shape
            count = prod(shape)
            if count*tape_bytes > tape_budget:
                raise ValueError(f'batched discrete_vjp tape needs {count*tape_bytes} bytes, '
                                 f'budget is {tape_budget}')
            if not shape:
                return run_one(data)
            return _restore_batch(jax.vmap(run_one)(_flatten_batch(data, shape)), shape)

        @run_recorded.def_vmap
        def recorded_batch(size, flags, token, data):
            # Rebind, rather than entering the raw implementation, so nested
            # mapped axes also become explicit leading dimensions before work.
            token, data = _broadcast(size, flags, (token, data))
            result = run_recorded(token, data)
            return result, jax.tree_util.tree_map(lambda _: True, result)

        def stage_pullback(u, h, stages, cotangent, constants, solve_constants):
            solver_constants, coefficients = solve_constants
            A = coefficients[0]
            points = u[None, :] + h*(A @ stages)
            def physical_jacobian(point):
                rhs = lambda value: physical(value, *constants)
                if stage_tangent_batch_size is None:
                    return jax.jacfwd(rhs)(point)
                _, linear = jax.linearize(rhs, point)
                columns = lax.map(linear, jnp.eye(n, dtype=point.dtype),
                                  batch_size=stage_tangent_batch_size)
                return columns.T
            jacobians = lax.map(physical_jacobian, points)
            if stage_linear_layout is not None:
                operator = StageChainOperator.create(stage_linear_layout, A, h, jacobians)
                multiplier = operator.solve(cotangent.reshape(-1), transpose=True)
            else:
                identity = jnp.eye(s*n, dtype=stages.dtype).reshape(s, n, s, n)
                matrix = (identity-h*A[:, None, :, None]
                          * jacobians[:, :, None, :]).reshape(s*n, s*n)
                # Transpose the registered full linear action, not its frozen
                # Newton factors; this also honors a user exact solve callback.
                _, transpose = jax.vjp(
                    lambda rhs: tangent_solve(matrix, rhs, *solver_constants),
                    jnp.zeros((s*n,), dtype=stages.dtype))
                multiplier, = transpose(cotangent.reshape(-1))

            def residual(start, width, coefficients):
                nodes = start[None, :] + width*(A @ stages)
                evaluate = lambda point: physical(point, *coefficients)
                values = (jax.vmap(evaluate)(nodes) if stage_rhs == 'vmap'
                          else lax.map(evaluate, nodes))
                return (stages-values).reshape(-1)
            _, pull = jax.vjp(residual, u, h, constants)
            return pull(-multiplier)

        def reverse_one(data):
            args, constants, algorithm_args, solve_constants, out, tape, cot = data
            _, start_time, final_time, first_width, floor = args
            _, coefficients = solve_constants
            _, b, _, queries, boundaries = coefficients
            zeros = jax.tree_util.tree_map(_zero, constants)
            # All floating outputs are covered: ts is the fixed static grid;
            # status/count/mask outputs have float0 cotangents.
            state = (out['n_accepted']-1, cot['y_final'], cot['t_final'],
                     jnp.zeros_like(final_time), jnp.zeros_like(first_width),
                     jnp.zeros_like(floor), zeros)

            def body(carry):
                index, bar_u, bar_t, bar_tf, bar_h0, bar_floor, bar_constants = carry
                # Finished lanes under vmap may still execute this body. Their
                # first accepted record is valid; never gather padded zero roots.
                record = jax.tree_util.tree_map(lambda array: array[jnp.maximum(index, 0)], tape)
                u, t = record['u'], record['t']
                proposal = jnp.where(record['first_trial'], first_width, record['proposal'])
                (h, end), geometry_pull = jax.vjp(
                    lambda time, final, step, lower: geometry(time, final, step, lower, boundaries),
                    t, final_time, proposal, floor)
                (endpoint, polynomial), algebra_pull = jax.vjp(
                    lambda start, width, stages: algebra(start, width, stages, coefficients),
                    u, h, record['stages'])
                # Each emitted sample is visited exactly once overall. No
                # step-by-sample array or full parameter matrix is constructed.
                samples = (record['sample_end']-1, jnp.zeros_like(u),
                    jnp.zeros_like(polynomial), bar_u, jnp.zeros_like(t), jnp.zeros_like(h))

                def sample_body(value):
                    j, bu, bp, be, bt, bh = value
                    query = queries[jnp.maximum(j, 0)]
                    g = cot['ys'][jnp.maximum(j, 0)]
                    theta = (query-t)/h
                    def interpolate(start, poly, fraction):
                        value = poly[-1]
                        for k in range(poly.shape[0]-2, -1, -1):
                            value = poly[k] + fraction*value
                        return start + fraction*value
                    _, pull = jax.vjp(interpolate, u, polynomial, theta)
                    gu, gp, gt = pull(g)
                    at_end = query == end
                    # Exact endpoint override from the forward emitter.
                    bu = bu + jnp.where(at_end, jnp.zeros_like(gu), gu)
                    bp = bp + jnp.where(at_end, jnp.zeros_like(gp), gp)
                    be = be + jnp.where(at_end, g, jnp.zeros_like(g))
                    gt = jnp.where(at_end, jnp.zeros_like(gt), gt)
                    return (j-1, bu, bp, be, bt-gt/h, bh-gt*theta/h)

                _, direct_u, bar_poly, bar_endpoint, direct_t, direct_h = lax.while_loop(
                    lambda value: value[0] >= record['sample_start'], sample_body, samples)
                au, ah, ak = algebra_pull((bar_endpoint, bar_poly))
                bu, bh = direct_u+au, direct_h+ah
                bc = jax.tree_util.tree_map(_zero, constants)
                if mode == 'doubling':
                    full, first, second = record['stages'].reshape(3, s, n)
                    kfull, kfirst, ksecond = ak.reshape(3, s, n)
                    half = .5*h
                    u_first = u + half*(b @ first)
                    gu, gh, gc = stage_pullback(u_first, half, second, ksecond, constants, solve_constants)
                    # The second-half root depends on the first-half endpoint.
                    bu, bh, bc = bu+gu, bh+.5*gh+.5*jnp.vdot(gu, b @ first), _add(bc, gc)
                    kfirst = kfirst + half*b[:, None]*gu[None, :]
                    gu, gh, gc = stage_pullback(u, half, first, kfirst, constants, solve_constants)
                    bu, bh, bc = bu+gu, bh+.5*gh, _add(bc, gc)
                    gu, gh, gc = stage_pullback(u, h, full, kfull, constants, solve_constants)
                else:
                    gu, gh, gc = stage_pullback(u, h, record['stages'], ak, constants, solve_constants)
                bu, bh, bc = bu+gu, bh+gh, _add(bc, gc)
                gt, gtf, gp, gf = geometry_pull((bh, bar_t))
                return (index-1, bu, direct_t+gt, bar_tf+gtf,
                    bar_h0+jnp.where(record['first_trial'], gp, jnp.zeros_like(gp)),
                    bar_floor+gf, _add(bar_constants, bc))

            _, bu, bt, btf, bh0, bf, bc = lax.while_loop(lambda carry: carry[0] >= 0, body, state)
            bu = bu + cot['ys'][0]  # initial sample is emitted once, outside steps
            return ((bu, bt, btf, bh0, bf), bc,
                    jax.tree_util.tree_map(_zero, algorithm_args),
                    jax.tree_util.tree_map(_zero, solve_constants))

        def reverse_recomputed(data):
            args, constants, algorithm_args, solve_constants, out, tape, cot = data
            _, start_time, final_time, first_width, floor = args
            _, coefficients = solve_constants
            _, b, _, queries, boundaries = coefficients
            zeros = jax.tree_util.tree_map(_zero, constants)
            # All floating outputs are covered: ts is the fixed static grid;
            # status/count/mask outputs have float0 cotangents.
            state = (out['n_accepted']-1, cot['y_final'], cot['t_final'],
                     jnp.zeros_like(final_time), jnp.zeros_like(first_width),
                     jnp.zeros_like(floor), zeros)

            def body(bundle):
                carry, replay_valid = bundle
                index, bar_u, bar_t, bar_tf, bar_h0, bar_floor, bar_constants = carry
                # Recompute batches map this scalar loop lane by lane; only
                # actual accepted records are replayed, never padded roots.
                record = jax.tree_util.tree_map(lambda array: array[jnp.maximum(index, 0)], tape)
                u, t = record['u'], record['t']
                proposal = jnp.where(record['first_trial'], first_width, record['proposal'])
                (h, end), geometry_pull = jax.vjp(
                    lambda time, final, step, lower: geometry(time, final, step, lower, boundaries),
                    t, final_time, proposal, floor)
                slopes = lax.stop_gradient(replay(u, h, *algorithm_args[1]))
                record = dict(record, stages=slopes)
                root_valid = jnp.all(jnp.isfinite(slopes))
                def accepted_replay(_):
                    next_index = jnp.minimum(index+1, tape['u'].shape[0]-1)
                    expected_endpoint = jnp.where(index+1 < out['n_accepted'],
                                                  tape['u'][next_index], out['y_final'])
                    (endpoint, polynomial), algebra_pull = jax.vjp(
                        lambda start, width, stages: algebra(start, width, stages, coefficients),
                        u, h, record['stages'])
                    # Each emitted sample is visited exactly once overall. No
                    # step-by-sample array or full parameter matrix is constructed.
                    samples = (record['sample_end']-1, jnp.zeros_like(u),
                        jnp.zeros_like(polynomial), bar_u, jnp.zeros_like(t), jnp.zeros_like(h))

                    samples = (samples, jnp.bool_(True))

                    def sample_body(bundle):
                        value, sample_valid = bundle
                        j, bu, bp, be, bt, bh = value
                        query = queries[jnp.maximum(j, 0)]
                        g = cot['ys'][jnp.maximum(j, 0)]
                        theta = (query-t)/h
                        def interpolate(start, poly, fraction):
                            value = poly[-1]
                            for k in range(poly.shape[0]-2, -1, -1):
                                value = poly[k] + fraction*value
                            return start + fraction*value
                        interpolated, pull = jax.vjp(interpolate, u, polynomial, theta)
                        gu, gp, gt = pull(g)
                        at_end = query == end
                        # Exact endpoint override from the forward emitter.
                        bu = bu + jnp.where(at_end, jnp.zeros_like(gu), gu)
                        bp = bp + jnp.where(at_end, jnp.zeros_like(gp), gp)
                        be = be + jnp.where(at_end, g, jnp.zeros_like(g))
                        gt = jnp.where(at_end, jnp.zeros_like(gt), gt)
                        emitted = jnp.where(at_end, endpoint, interpolated)
                        sample_valid = sample_valid & jnp.where(
                            at_end,
                            jnp.all(emitted == out['ys'][jnp.maximum(j, 0)]),
                            sample_replay_consistent(u, h, coefficients[2], slopes,
                                theta, emitted, out['ys'][jnp.maximum(j, 0)]))
                        return (j-1, bu, bp, be, bt-gt/h, bh-gt*theta/h), sample_valid

                    sample_values, samples_valid = lax.while_loop(
                        lambda bundle: bundle[0][0] >= record['sample_start'], sample_body, samples)
                    _, direct_u, bar_poly, bar_endpoint, direct_t, direct_h = sample_values
                    au, ah, ak = algebra_pull((bar_endpoint, bar_poly))
                    bu, bh = direct_u+au, direct_h+ah
                    bc = jax.tree_util.tree_map(_zero, constants)
                    if mode == 'doubling':
                        full, first, second = record['stages'].reshape(3, s, n)
                        kfull, kfirst, ksecond = ak.reshape(3, s, n)
                        half = .5*h
                        u_first = u + half*(b @ first)
                        gu, gh, gc = stage_pullback(u_first, half, second, ksecond, constants, solve_constants)
                        # The second-half root depends on the first-half endpoint.
                        bu, bh, bc = bu+gu, bh+.5*gh+.5*jnp.vdot(gu, b @ first), _add(bc, gc)
                        kfirst = kfirst + half*b[:, None]*gu[None, :]
                        gu, gh, gc = stage_pullback(u, half, first, kfirst, constants, solve_constants)
                        bu, bh, bc = bu+gu, bh+.5*gh, _add(bc, gc)
                        gu, gh, gc = stage_pullback(u, h, full, kfull, constants, solve_constants)
                    else:
                        gu, gh, gc = stage_pullback(u, h, record['stages'], ak, constants, solve_constants)
                    bu, bh, bc = bu+gu, bh+gh, _add(bc, gc)
                    gt, gtf, gp, gf = geometry_pull((bh, bar_t))
                    next_carry = (index-1, bu, direct_t+gt, bar_tf+gtf,
                        bar_h0+jnp.where(record['first_trial'], gp, jnp.zeros_like(gp)),
                        bar_floor+gf, _add(bar_constants, bc))
                    parity = root_valid & jnp.all(endpoint == expected_endpoint) & samples_valid
                    return next_carry, replay_valid & parity

                return lax.cond(root_valid, accepted_replay,
                                lambda _: (carry, jnp.bool_(False)), operand=None)

            final, replay_valid = lax.while_loop(
                lambda bundle: (bundle[0][0] >= 0) & bundle[1], body,
                (state, jnp.bool_(True)))
            _, bu, bt, btf, bh0, bf, bc = final
            bu = bu + cot['ys'][0]  # initial sample is emitted once, outside steps
            gradients = ((bu, bt, btf, bh0, bf), bc,
                    jax.tree_util.tree_map(_zero, algorithm_args),
                    jax.tree_util.tree_map(_zero, solve_constants))
            # A failed re-evaluation is not a new solution. Nonzero objective
            # cotangents are refused; an explicitly zero one remains zero.
            return lax.cond(replay_valid, lambda _: gradients, invalid_one, data)

        def invalid_one(data):
            args, constants, algorithm_args, solve_constants, _, _, cot = data
            active = jnp.bool_(False)
            for value in jax.tree_util.tree_leaves(cot):
                if value.dtype != jax.dtypes.float0:
                    active = active | jnp.any(value != 0)
            def invalid(value):
                zero = _zero(value)
                if zero.dtype == jax.dtypes.float0:
                    return zero
                return jnp.where(active, jnp.full_like(zero, jnp.nan), zero)
            # Even algorithm-only inputs are invalid when an invalid trajectory
            # is differentiated. A zero output cotangent still returns all zero.
            return jax.tree_util.tree_map(invalid, (args, constants, algorithm_args, solve_constants))

        reverse_impl = reverse_recomputed if recompute else reverse_one

        @custom_vmap
        def guarded_reverse(valid, data):
            shape = valid.shape
            if prod(shape)*tape_bytes > tape_budget:
                raise ValueError(f'batched discrete_vjp backward tape needs '
                    f'{prod(shape)*tape_bytes} bytes, budget is {tape_budget}')
            if not shape:
                return lax.cond(valid, reverse_impl, invalid_one, data)
            flags = valid.reshape(-1)
            flat = _flatten_batch(data, shape)

            def some_valid(payload):
                # Copy an entire coherent valid lane (including closure values),
                # never fabricate a zero state/root for an inactive domain.
                first = jnp.argmax(flags)
                def substitute(value):
                    if value.dtype == jax.dtypes.float0:
                        return value
                    return jnp.where(flags.reshape((flags.size,)+(1,)*(value.ndim-1)),
                        value, jnp.broadcast_to(value[first], value.shape))
                safe = jax.tree_util.tree_map(substitute, payload)
                if recompute:
                    # Keep replay failure conditionals scalar, including under
                    # nested case/cotangent maps. This bounded lane map makes
                    # no claim that invalid root algebra is safe to select.
                    result = lax.map(reverse_impl, safe)
                else:
                    result = jax.vmap(reverse_impl)(safe)
                invalid = jax.vmap(invalid_one)(payload)
                def select(good, bad):
                    if good.dtype == jax.dtypes.float0:
                        return good
                    mask = flags.reshape((flags.size,)+(1,)*(good.ndim-1))
                    return jnp.where(mask, good, bad)
                # Mask before any transpose reduction of shared coefficients.
                return jax.tree_util.tree_map(select, result, invalid)

            result = lax.cond(jnp.any(flags), some_valid,
                              lambda payload: jax.vmap(invalid_one)(payload), flat)
            return _restore_batch(result, shape)

        @guarded_reverse.def_vmap
        def reverse_batch(size, flags, valid, data):
            valid, data = _broadcast(size, flags, (valid, data))
            result = guarded_reverse(valid, data)
            return result, jax.tree_util.tree_map(lambda _: True, result)

        @jax.custom_vjp
        def trajectory(args, constants, algorithm_args, solve_constants):
            out, _ = run_recorded(jnp.int32(0), (args, algorithm_args))
            return out

        def forward(args, constants, algorithm_args, solve_constants):
            out, tape = run_recorded(jnp.int32(0), (args, algorithm_args))
            return out, (args, constants, algorithm_args, solve_constants, out, tape)

        def backward(residual, cotangent):
            out = residual[-2]
            valid = out['finished'] & jnp.all(out['sample_mask']) & (out['n_accepted'] > 0)
            valid = (valid & jnp.all(jnp.isfinite(out['ys']))
                     & jnp.all(jnp.isfinite(out['y_final'])) & jnp.isfinite(out['t_final']))
            return guarded_reverse(valid, (*residual, cotangent))

        trajectory.defvjp(forward, backward)
        return trajectory(inputs, physical_args, primal_args, solve_args)

    return solve
