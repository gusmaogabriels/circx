"""Diagonal coordinates for an admissible square nonlinear system."""

from numbers import Integral

import jax
import jax.numpy as jnp

from .feasible_root import feasible_root


def scaled_feasible_root(
    residual, seed, bounds, admissible, *, state_scales, row_scales, iterations=40
):
    """Solve F(x)=0 in y=x/state_scales and return x in its original units.

    Provide fixed positive references for the unknowns and the residual rows.
    Each scale and the absolute tolerance bounds may be a scalar or a vector
    matching the flat floating seed. The callbacks always receive physical x.
    Implicit derivatives use the transformed residual at a regular root.
    A failed physical check or invalid scale returns a vector of NaNs.
    """
    seed = jnp.asarray(seed)
    if seed.ndim != 1 or not seed.size or seed.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("expected a nonempty flat float32 or float64 seed")
    if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")

    def vector(value):
        value = jnp.asarray(value)
        if value.shape not in ((), seed.shape) or jnp.iscomplexobj(value):
            raise ValueError("expected a real scalar or a vector matching the seed")
        return jax.lax.stop_gradient(jnp.broadcast_to(value.astype(seed.dtype), seed.shape))

    sx, sf, tol = map(vector, (state_scales, row_scales, bounds))

    def positive(a):
        return jnp.all(jnp.isfinite(a) & (a > 0))

    y0 = seed / sx
    valid = (
        positive(sx)
        & positive(sf)
        & positive(tol)
        & positive(tol / sf)
        & jnp.all(jnp.isfinite(y0) & ((seed == 0) | (y0 != 0)))
    )

    def evaluate(x):
        value = jnp.asarray(residual(x))
        if value.shape != seed.shape or value.dtype != seed.dtype:
            raise TypeError("residual must match seed shape and dtype")
        return value

    def feasible(y):
        x = sx * y
        allowed = jnp.asarray(admissible(x))
        if allowed.shape != () or allowed.dtype != jnp.bool_:
            raise TypeError("admissible must return one Boolean")
        return valid & jnp.all(jnp.isfinite(x) & ((y == 0) | (x != 0))) & allowed

    y = feasible_root(
        lambda z: evaluate(sx * z) / sf, y0, tol / sf, feasible, iterations=iterations
    )
    x = sx * y
    # Division can round a failed row onto its threshold. Check the original
    # equations again and propagate rejection through implicit sensitivities.
    accepted = feasible(y) & jnp.all(jnp.abs(evaluate(x)) <= tol)
    return x * jax.lax.stop_gradient(jnp.where(accepted, jnp.ones_like(x), jnp.nan))
