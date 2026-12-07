"""Version 1 local arithmetic consistency check for sampled root replay.

This is not a root uniqueness, conditioning, or gradient accuracy certificate.
The caller retains its exact endpoint/history and finite-root checks. The
separately qualified external state/gradient budgets are not inputs here.

For P = h (C K), p = u + theta * Horner(P, theta), let d,m = C.shape.
At most N = 2*d*(m+1)+8 elementary roundings cover the literal component
expression and a small counting margin. FMA or reassociation using no more
nontrivial operations is allowed; approximate/reduced-precision arithmetic is
not. With unit roundoff e=2**-53 and gamma=N*e/(1-N*e), the normal-arithmetic
error of either evaluation is bounded by gamma*A, where

    A = abs(u) + sum_j abs(theta)**(j+1)
                        * abs(h) * sum_k abs(C[j,k])*abs(K[k]).

The positive evaluation Ahat can itself underestimate A. gamma < 1/8 and
the factor four below cover both evaluations, that underestimate, and final
bound rounding: 2*gamma/(1-gamma) < 4*gamma. The magnitude is cancellation
aware: it uses absolute terms, never abs(C@K) or abs(the final sample).

The absolute underflow allowance uses the smallest *normal* binary64 number,
not an unrepresentable half-subnormal. Each elementary operation may lose at
most a normal-minimum term at each input/output due to gradual underflow or
flush-to-zero. For 0 <= theta <= 1, its downstream amplification is bounded
by G=max(1,abs(h))*max(1,max(abs(C)))*max(1,max(abs(K)), componentwise).
16*N*tiny*G covers both evaluations and magnitude/bound construction, with
rounding slack. This deliberately refuses overflow in Ahat, G, or the bound;
it does not infer safety from a finite result after cancellation. The bound
assumes ordinary binary64 add/multiply/reduction of the stated expression,
round-to-nearest or fused operations, and no extra algebraic approximation.
It is a scoped floating-point consistency contract, not a compiler theorem.
"""
import math

import jax.numpy as jnp
from jax import lax

REPLAY_SAMPLE_CERTIFICATE = 'binary64_absolute_roundoff_v1'


def sample_replay_consistent(start, width, dense, stages, theta, actual, expected):
    """Check both finite reconstructions against a binary64 roundoff envelope."""
    if (dense.ndim != 2 or stages.ndim != 2 or
            dense.shape[1] != stages.shape[0] or
            start.shape != actual.shape or start.shape != expected.shape or
            start.ndim != 1 or stages.shape[1] != start.shape[0] or
            width.shape != () or theta.shape != ()):
        raise ValueError('roundoff replay requires scalar geometry and matrix stage data')
    values = (start, width, dense, stages, theta, actual, expected)
    if any(value.dtype != jnp.float64 for value in values):
        raise TypeError('roundoff replay requires binary64 inputs')
    # This is a nondifferentiated validity predicate; all original pullbacks
    # remain in the caller. Stop values here, never any mathematical operand.
    start, width, dense, stages, theta, actual, expected = (
        lax.stop_gradient(value) for value in values)
    degree, terms = dense.shape
    if degree < 1 or terms < 1:
        raise ValueError('roundoff replay requires nonempty polynomial and stage axes')
    count = 2*degree*(terms+1)+8
    unit = 2.**-53
    if count*unit >= 1./8:
        raise ValueError('roundoff replay operation count exceeds its bound contract')
    gamma = math.nextafter((count*unit)/(1.-count*unit), math.inf)
    tiny = jnp.finfo(jnp.float64).tiny
    magnitude = jnp.abs(width)*(jnp.abs(dense) @ jnp.abs(stages))
    positive = magnitude[-1]
    for index in range(degree-2, -1, -1):
        positive = magnitude[index] + jnp.abs(theta)*positive
    positive = jnp.abs(start) + jnp.abs(theta)*positive
    gain = (jnp.maximum(1., jnp.abs(width))
            * jnp.maximum(1., jnp.max(jnp.abs(dense)))
            * jnp.maximum(1., jnp.max(jnp.abs(stages), axis=0)))
    envelope = 4.*gamma*positive + (16.*count*tiny)*gain
    envelope = jnp.nextafter(envelope, jnp.full_like(envelope, jnp.inf))
    difference = jnp.abs(actual-expected)
    valid = (jnp.all(jnp.isfinite(jnp.concatenate([
        value.reshape(-1) for value in
        (start, width, dense, stages, theta, actual, expected,
         magnitude, positive, gain, envelope, difference)])))
        & (width > 0.) & (theta >= 0.) & (theta <= 1.))
    return valid & jnp.all(difference <= envelope)
