"""Opt-in displacement-limited integration on a fixed chemical partition."""
from dataclasses import replace
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .._api import BackwardEuler, DAEProblem, ODEProblem, simulate
from ..core.integration.finite_rate import _floating_dependencies
from .chemical_dae import ChemicalPartition, _state_velocity


class ManifoldHistory(NamedTuple):
    """Physical species at requested clocks; counts and peak ratios per interval."""

    states: object
    success: object
    accepted: object
    rejected: object
    max_ratio: object


class _Trial(NamedTuple):
    time: object
    state: object
    retry_step: object
    accepted: object
    rejected: object
    max_ratio: object
    valid: object


def make_manifold_stepper(partition, method=None, *, max_attempts=4096, loop="while"):
    """Build once per static chemistry/layout. Pass parameters, clocks and limits at runtime.

    Accept a chemical_dae partition, ODEProblem or DAEProblem. For a plain
    problem, limits and outputs use the supplied state coordinates (x then z
    for a DAE). Advance sequentially to clocks including forcing breakpoints.
    Cap physical species displacement, including algebraic motion, and test each
    implicit endpoint. The cap does not estimate local truncation error. The
    budget counts all attempts per clock interval. A failed clock and its suffix
    return NaN species. JVP follows the realized decisions on a regular branch.
    Choose "while" for dynamic termination or "bounded" for a static fori_loop
    with identity passes after termination. The bounded layout also supports
    reverse mode on regular successful trajectories. Its bound is per interval.
    """
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, Integral) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive static integer")
    if loop not in ("while", "bounded"):
        raise ValueError('loop must be "while" or "bounded"')
    if isinstance(partition, ChemicalPartition):
        problem = partition.problem
        coordinates = partition.species_states
        displacement = partition._species_change
        velocity = partition.species_velocity
    elif isinstance(partition, (ODEProblem, DAEProblem)):
        problem = partition
        coordinates = displacement = jnp.asarray
        def velocity(t, state, parameters):
            return _state_velocity(problem, t, state, parameters)
    else:
        raise TypeError("Supply an ODEProblem, DAEProblem or chemical_dae partition")
    method = BackwardEuler() if method is None else method
    if isinstance(problem, DAEProblem):
        nx = jnp.asarray(problem.initial_x).size
        size = nx + jnp.asarray(problem.initial_z).size
        dtype = jnp.asarray(problem.initial_x).dtype
        def with_initial(state):
            return replace(problem, initial_x=state[:nx], initial_z=state[nx:])
    else:
        size = jnp.asarray(problem.initial).size
        dtype = jnp.asarray(problem.initial).dtype
        def with_initial(state):
            return replace(problem, initial=state)

    def endpoint(state, time, end, parameters):
        trial = simulate(with_initial(state), parameters, grid=jnp.stack((time, end)), method=method)
        return trial.states[-1], trial.success

    # A failed trial only selects a retry. Its undefined implicit derivative
    # must never enter the pullback of a later successful trajectory.
    bounded_endpoint = jax.custom_jvp(endpoint)

    @bounded_endpoint.defjvp
    def endpoint_jvp(primals, tangents):
        (value, ok), push = jax.linearize(endpoint, *primals)
        direction = jax.lax.cond(ok, lambda: push(*tangents)[0], lambda: jnp.zeros_like(value))
        return (value, ok), (direction, jnp.zeros_like(ok, dtype=jax.dtypes.float0))

    trial_endpoint = bounded_endpoint if loop == "bounded" else endpoint

    def integrate(parameters, anchors, max_step, change):
        anchors = jnp.asarray(anchors, dtype=dtype)
        max_step = jnp.asarray(max_step, dtype=dtype)
        change = jnp.broadcast_to(jnp.asarray(change, dtype=dtype), (size,))
        if anchors.ndim != 1 or anchors.size < 2 or max_step.shape != ():
            raise ValueError("Supply a vector of at least two clocks and a scalar maximum step")
        first = simulate(problem, parameters, grid=anchors[:1], method=method)
        valid = (first.success & jnp.all(jnp.isfinite(anchors)) & jnp.all(jnp.diff(anchors) > 0)
                 & jnp.isfinite(max_step) & (max_step > 0)
                 & jnp.all(jnp.isfinite(change) & (change > 0)))
        zero = jnp.zeros((), dtype)
        count = jnp.zeros((), jnp.int32)

        def interval(carry, goal):
            time, state, alive = carry
            seed = _Trial(time, state, zero, count, count, zero, alive)

            def retry_needed(step):
                return (step.valid & (step.time < goal)
                        & (step.accepted + step.rejected < max_attempts))

            def attempt(step):
                remaining = goal - step.time
                def propose():
                    speed = jnp.max(jnp.abs(velocity(step.time, step.state, parameters)) / change)
                    cap = jnp.where(speed > 0, .9 / jnp.where(speed > 0, speed, 1), max_step)
                    return jnp.where(jnp.isfinite(speed), jnp.minimum(max_step, cap), jnp.nan)
                proposed = jax.lax.cond(step.retry_step > 0, lambda: step.retry_step, propose)
                h = jnp.minimum(remaining, proposed)
                end = jnp.where(h >= remaining, goal, step.time + h)
                candidate, ok = trial_endpoint(step.state, step.time, end, parameters)
                ratio = jax.lax.cond(ok,
                    lambda: jnp.max(jnp.abs(displacement(candidate - step.state)) / change),
                    lambda: jnp.asarray(jnp.inf, dtype))
                accepted = ok & jnp.isfinite(ratio) & (ratio <= 1 + 1e-10)
                def accept():
                    return _Trial(end, candidate, zero, step.accepted + 1, step.rejected,
                                  jnp.maximum(step.max_ratio, ratio), step.valid)
                def reject():
                    shrink = jnp.where(jnp.isfinite(ratio) & (ratio > 1), .9 / jnp.where(
                        ratio > 1, ratio, 1), .5)
                    retry = h * jnp.minimum(.5, shrink)
                    return _Trial(step.time, step.state, retry, step.accepted, step.rejected + 1,
                                  step.max_ratio, jnp.isfinite(retry) & (step.time + retry > step.time))
                return jax.lax.cond(accepted, accept, reject)

            if loop == "while":
                last = jax.lax.while_loop(retry_needed, attempt, seed)
            else:
                # Save the small carry for reverse mode and rematerialize each
                # active trial. Keep the expensive solve inside the scalar cond.
                @jax.checkpoint
                def slot(_, step):
                    return jax.lax.cond(retry_needed(step), attempt, lambda s: s, step)
                last = jax.lax.fori_loop(0, max_attempts, slot, seed)
            reached = last.valid & (last.time == goal)
            return (last.time, last.state, reached), (last.state, reached, last.accepted,
                                                       last.rejected, last.max_ratio)

        (_, _, ok), (tail, reached, accepted, rejected, peak) = jax.lax.scan(
            interval, (anchors[0], first.states[0], valid), anchors[1:])
        states = jnp.concatenate((first.states[:1], tail))
        reached = jnp.concatenate((valid[None], reached))
        marker = jax.lax.stop_gradient(jnp.where(reached, zero, jnp.nan))
        dependency = _floating_dependencies((parameters, anchors, max_step, change, first.states[0]), dtype)
        values = jnp.where(reached[:, None], coordinates(states), jnp.nan)
        return ManifoldHistory(values + marker[:, None]*dependency, ok, accepted, rejected,
                               jax.lax.stop_gradient(peak))
    return jax.jit(integrate)
