"""Conservative transport pilot and fixed-schedule replay on uniform 1-D grids."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .transport import FLOOR, HIGHER_SCHEMES, _prepare, stage


class TransportResult(NamedTuple):
    state: jax.Array
    success: jax.Array
    boundary_transfer: jax.Array
    schedule: jax.Array
    steps: jax.Array
    rejected: jax.Array


def _operators(y, inlet, courant, fourier, weights, carrier_feed, scheme):
    y, inlet, co, fo, w, feed, valid = _prepare(y, inlet, courant, fourier, weights, carrier_feed)
    floor = max(FLOOR, 8 * jnp.finfo(y.dtype).eps)

    def restriction(z):
        slack = 1 - z @ w
        carrier = jnp.min(slack)
        donor = carrier
        if inlet is not None:
            carrier = jnp.minimum(carrier, 1 - inlet @ w)
            # A reconstructed exit can read the last velocity even though
            # the outlet half-cell has zero advective divergence.
            uses_exit = scheme in HIGHER_SCHEMES or (
                len(z) == 2 and scheme == "upwind2"
            )
            if not uses_exit:
                donor = jnp.min(slack[:-1])
            donor = jnp.minimum(donor, 1 - inlet @ w)
        speed = co if feed is None else co * feed / jnp.maximum(donor, floor) ** 2
        return 2 * (speed + jnp.max(fo)), carrier > floor

    def trial(z, dt):
        def euler(x):
            freq, feasible = restriction(x)
            v, ok, flux, _ = stage(x, inlet, dt * co, dt * fo, w, feed, scheme=scheme)
            return v, ok & feasible & (dt * freq <= 0.85), flux

        a, ok1, first = euler(z)
        b, ok2, second = euler(a)
        updated = 0.5 * (z + b)
        transfer = (
            jnp.zeros_like(z[0])
            if inlet is None
            else 0.5 * ((first[0] - first[-1]) + (second[0] - second[-1]))
        )
        return updated, ok1 & ok2 & jnp.all(jnp.isfinite(transfer)), transfer

    return y, valid, restriction, trial


def _finish(z, ok, flux, schedule, steps, rejected):
    ok = ok & jnp.all(jnp.isfinite(z)) & jnp.all(jnp.isfinite(flux))
    factor = jax.lax.stop_gradient(jnp.where(ok, 1.0, jnp.nan))
    return TransportResult(z * factor, ok, flux * factor, schedule, steps, rejected)


@partial(jax.jit, static_argnames=("budget", "scheme"))
def adaptive_transport(
    y,
    inlet,
    courant,
    fourier,
    weights,
    carrier_feed=None,
    *,
    scheme="upwind2",
    budget=256,
    max_fraction=1.0,
):
    """Plan a feasible transport interval. Accuracy needs separate refinement.

    Courant and Fourier numbers span the full interval. Supply a constant
    inlet for mirrored outflow or None for periodic flow. The padded schedule
    stores accepted fractions only. Use replay_transport for derivatives.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive static integer")
    y, valid, restriction, trial = _operators(
        y, inlet, courant, fourier, weights, carrier_feed, scheme
    )
    limit = jnp.asarray(max_fraction, dtype=y.dtype)
    if limit.ndim:
        raise ValueError("max_fraction must be scalar")
    valid = valid & (limit > 0) & (limit <= 1)
    one = jnp.ones((), dtype=y.dtype)

    def more(carry):
        _, left, cap, steps, rejects, _, _, _ = carry
        return valid & (left > 0) & (left - cap < left) & (steps + rejects < budget)

    def step(carry):
        z, left, cap, steps, rejects, flux, fractions, correction = carry
        rate, domain = restriction(z)
        dt = jnp.minimum(left, jnp.minimum(cap, 0.80 / jnp.maximum(0.80, rate)))
        v, passed, net = trial(z, dt)
        accept = domain & passed & (left - dt < left)
        # Kahan subtraction keeps a long sequence of small steps from
        # failing the independent schedule sum check. Rejected steps
        # change neither the clock nor its correction.
        decrement = dt + correction
        remaining = left - decrement
        lost = (remaining - left) + decrement
        remaining = jnp.where(
            (dt == left) | (remaining <= jnp.finfo(y.dtype).eps / 2), 0.0, remaining
        )
        return (
            jnp.where(accept, v, z),
            jnp.where(accept, remaining, left),
            jnp.where(accept, limit, dt / 2),
            steps + accept.astype(jnp.int32),
            rejects + (~accept).astype(jnp.int32),
            jnp.where(accept, flux + net, flux),
            fractions.at[steps].set(jnp.where(accept, dt, 0.0)),
            jnp.where(accept, lost, correction),
        )

    z, left, _, steps, rejects, flux, schedule, _ = jax.lax.while_loop(
        more,
        step,
        (
            y,
            one,
            limit,
            jnp.int32(0),
            jnp.int32(0),
            jnp.zeros_like(y[0]),
            jnp.zeros(budget, y.dtype),
            jnp.zeros((), y.dtype),
        ),
    )
    ok = valid & (left == 0) & (jnp.abs(schedule.sum() - 1) <= 32 * jnp.finfo(y.dtype).eps)
    return _finish(z, ok, flux, jax.lax.stop_gradient(schedule), steps, rejects)


@partial(jax.jit, static_argnames=("scheme",))
def replay_transport(
    y, inlet, courant, fourier, weights, carrier_feed=None, *, schedule, scheme="upwind2"
):
    """Replay accepted fractions, rechecking both stages. Trailing zeros are allowed."""
    y, valid, _, trial = _operators(y, inlet, courant, fourier, weights, carrier_feed, scheme)
    fractions = jax.lax.stop_gradient(jnp.asarray(schedule, dtype=y.dtype))
    if fractions.ndim != 1 or not fractions.size:
        raise ValueError("expected a nonempty vector of fractions")
    n = jnp.sum(fractions > 0)
    valid = (
        valid
        & jnp.all(fractions >= 0)
        & jnp.all((fractions > 0) == (jnp.arange(len(fractions)) < n))
        & (jnp.abs(fractions.sum() - 1) <= 32 * jnp.finfo(y.dtype).eps)
    )

    def step(carry, dt):
        z, ok, flux = carry

        # A conditional around the complete trial can give an incorrect
        # transpose under nested CPU scans. Select the result elementwise.
        # Padded entries use a safe zero step and never change the ledger.
        active = ok & (dt > 0)
        new, passed, net = trial(jnp.where(active, z, 0.), jnp.where(active, dt, 0.))
        proposed = (new, passed, flux + net)
        return jax.tree.map(lambda a, b: jnp.where(active, a, b), proposed, carry), None

    (z, ok, flux), _ = jax.lax.scan(step, (y, valid, jnp.zeros_like(y[0])), fractions)
    return _finish(z, ok, flux, fractions, n, jnp.int32(0))
