"""Endpoint precision checks and optional warm restart for bounded least squares."""
from math import isfinite
from numbers import Real
from typing import NamedTuple

import jax
import jax.numpy as jnp


class PrecisionCheck(NamedTuple):
    valid: jax.Array
    loss: jax.Array
    projected_gradient: jax.Array
    max_ratio: jax.Array


class RefinementResult(NamedTuple):
    x: jax.Array
    loss: jax.Array
    accepted: bool
    restarted: bool
    initial: PrecisionCheck
    final: PrecisionCheck


@jax.jit
def _compare(x, lo, hi, low, high, atol, rtol):
    r, jac = low
    z, J = high
    loss = .5 * (z @ z)
    gradient = J.T @ z
    projected = jnp.max(jnp.abs(jnp.clip(gradient, x - hi, x - lo)))

    def ratio(a, b):
        return jnp.max(jnp.abs(a-b) / (atol + rtol * jnp.abs(b)))

    gap = jnp.max(jnp.stack((ratio(r, z), ratio(jac, J),
                             ratio(.5 * (r @ r), loss), ratio(jac.T @ r, gradient))))
    valid = (jnp.all(jnp.isfinite(z)) & jnp.all(jnp.isfinite(J))
             & jnp.isfinite(loss) & jnp.all(jnp.isfinite(gradient))
             & jnp.isfinite(projected))
    return PrecisionCheck(valid, loss, projected, jnp.where(jnp.isfinite(gap), gap, jnp.inf))


def refine_fit(x, standard, guarded, resume, *, lower=-jnp.inf, upper=jnp.inf,
               gtol=1.e-7, atol=1.e-9, rtol=1.e-8):
    """Audit an existing solution, optionally restarting once in guarded mode.

    Each evaluator returns (weighted residual vector, its Jacobian) in identical
    parameter coordinates and observation order. Signal rejected trajectories
    with nonfinite outputs. Supply a bounded guarded optimizer as resume(x)
    returning a new parameter vector, or None to perform only the audit.
    A nonfinite guarded endpoint is rejected without attempting a restart.
    The host controls callbacks. The numerical comparison is JIT compiled.
    """
    if not jax.config.x64_enabled:
        raise ValueError("precision refinement requires JAX_ENABLE_X64=1")
    for v in (gtol, atol, rtol):
        if isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v < 0:
            raise ValueError("tolerances must be nonnegative finite scalars")
    if atol == 0:
        raise ValueError("atol must be positive")
    x = jnp.asarray(x, dtype=jnp.float64)
    if x.ndim != 1 or not x.size:
        raise ValueError("expected a nonempty vector")
    lo, hi = (jnp.broadcast_to(jnp.asarray(v, x.dtype), x.shape) for v in (lower, upper))

    def check_point(p):
        if p.shape != x.shape or not bool(jnp.all(jnp.isfinite(p) & (p >= lo) & (p <= hi))):
            raise ValueError("invalid or infeasible parameter vector")

    def evaluate(fn, p, shape=None):
        z, J = map(jnp.asarray, fn(p))
        if z.ndim != 1 or not z.size or J.shape != (z.size, p.size) or (
                shape is not None and z.shape != shape):
            raise ValueError("inconsistent residual or Jacobian shape")
        if z.dtype != jnp.float64 or J.dtype != jnp.float64:
            raise TypeError("precision audit expects float64 residual and Jacobian")
        return z, J

    check_point(x)
    low = evaluate(standard, x)
    high = evaluate(guarded, x, low[0].shape)
    initial = _compare(x, lo, hi, low, high, atol, rtol)
    accepted = bool(initial.valid & (initial.max_ratio <= 1)
                    & (initial.projected_gradient <= gtol))
    if accepted or resume is None or not bool(initial.valid):
        return RefinementResult(x, initial.loss, accepted, False, initial, initial)

    trial = jnp.asarray(resume(x), x.dtype)
    check_point(trial)
    final_high = evaluate(guarded, trial, high[0].shape)
    final = _compare(trial, lo, hi, evaluate(standard, trial, high[0].shape),
                     final_high, atol, rtol)
    # A residual discrepancy can persist. Only the guarded objective qualifies
    # the restarted endpoint. Never accept a worse guarded fit.
    accepted = bool(final.valid & (final.projected_gradient <= gtol)
                    & (final.loss <= initial.loss + atol + rtol * initial.loss))
    return RefinementResult(trial, final.loss, accepted, True, initial, final)
