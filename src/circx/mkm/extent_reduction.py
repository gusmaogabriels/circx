"""Species balances and named reaction-rate relations on resolved reactor windows."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class ExtentBalance(NamedTuple):
    accumulation: jax.Array
    transport: jax.Array
    chemistry: jax.Array
    residual: jax.Array


def extent_balance(stoichiometry, inventories, transport_increments, extent_increments):
    """Check successive intervals on one inventory basis. All increments are integrated.

    Rows of the matrix are species. Extents may be directed or signed net extents
    with matching columns. Transport is signed inward, including all cell faces.
    """
    matrix, states, transport, extents = map(
        jnp.asarray, (stoichiometry, inventories, transport_increments, extent_increments))
    if (states.ndim != 2 or states.shape[0] < 2 or matrix.ndim != 2
            or matrix.shape[0] != states.shape[1] or transport.shape != states[1:].shape
            or extents.shape != (transport.shape[0], matrix.shape[1])):
        raise ValueError("Supply one inventory row per time and one flow and extent row per interval")
    accumulation = jnp.diff(states, axis=0)
    chemistry = accumulation - transport
    return ExtentBalance(accumulation, transport, chemistry, chemistry - extents @ matrix.T)


class RateLumping(NamedTuple):
    """Original reaction order on both axes; only retained columns carry weights."""
    retained: jax.Array
    coefficients: jax.Array
    max_rate_error: jax.Array
    valid: jax.Array

    def reconstruct(self, rates):
        """Predict every original rate from the retained entries of a full-width input."""
        return jnp.asarray(rates) @ self.coefficients.T

    def effective_stoichiometry(self, stoichiometry):
        """Map retained rates into species sources, with zeros in unused columns."""
        return jnp.asarray(stoichiometry) @ self.coefficients


def fit_rate_lumping(rates, *, atol, rtol):
    """Select original rate columns and fit through the origin on a training window.

    Use instantaneous rates or extent increments divided by their interval lengths.
    atol (strictly positive) has rate units, and rtol is dimensionless. Each may
    be scalar or per reaction. The returned certificate concerns these rows only.
    Pivots are discrete; freeze a validated map for use in a differentiable RHS.
    """
    rates = jnp.asarray(rates)
    if rates.ndim != 2 or min(rates.shape) == 0 or not jnp.issubdtype(rates.dtype, jnp.floating):
        raise ValueError("Supply a nonempty floating time-by-reaction array")
    count = rates.shape[1]
    atol, rtol = (jnp.broadcast_to(jnp.asarray(x, rates.dtype), (count,)) for x in (atol, rtol))
    valid = (jnp.all(jnp.isfinite(rates)) & jnp.all(jnp.isfinite(atol) & (atol > 0))
             & jnp.all(jnp.isfinite(rtol) & (rtol >= 0)))
    values = jnp.where(valid, rates, 0)
    peak = jnp.max(jnp.abs(values), axis=0)
    scale = jnp.where(peak > 0, peak, 1)
    normalized = values / scale
    allowance = atol + rtol * peak

    def pivot(_, carry):
        residual, retained = carry
        score = jnp.max(jnp.abs(residual), axis=0) * scale / jnp.where(valid, allowance, 1)
        score = jnp.where(retained, 0, score)
        index = jnp.argmax(score)
        take = score[index] > 1
        column = residual[:, index]
        norm = jnp.linalg.norm(column)
        q = jnp.where(take, column / jnp.where(norm > 0, norm, 1), 0)
        # Reorthogonalize to avoid selecting the same direction under roundoff.
        residual = residual - jnp.outer(q, q @ residual)
        residual = residual - jnp.outer(q, q @ residual)
        return residual, retained.at[index].set(retained[index] | take)

    _, retained = jax.lax.fori_loop(
        0, min(rates.shape), pivot, (normalized, jnp.zeros(count, dtype=bool)))
    design = jnp.where(retained, normalized, 0)
    weights = (jnp.linalg.pinv(design) @ normalized).T
    coefficients = jnp.where(retained[None, :], weights * (scale[:, None] / scale), 0)
    coefficients = jnp.where(retained[:, None], jnp.eye(count, dtype=rates.dtype), coefficients)
    error = jnp.max(jnp.abs(values - values @ coefficients.T), axis=0)
    return RateLumping(retained, coefficients, error, valid & jnp.all(error <= allowance))


class LumpingReplay(NamedTuple):
    passed: jax.Array
    rate_error: jax.Array
    inventory_error: jax.Array


def replay_rate_lumping(lumping, stoichiometry, extent_increments, dt, *, rate_atol,
                        inventory_atol):
    """Apply a frozen map to independent intervals, retaining the first inventory as baseline.

    Test every original rate and every cumulative chemical inventory error against
    declared absolute allowances. The transport contribution is the same in both
    replays. A separate coupled integration is needed if substitution changes flow.
    """
    extents, dt, matrix = map(jnp.asarray, (extent_increments, dt, stoichiometry))
    if (extents.ndim != 2 or extents.shape[0] == 0 or dt.shape != (extents.shape[0],)
            or matrix.ndim != 2 or matrix.shape[1] != extents.shape[1]
            or lumping.coefficients.shape != (extents.shape[1], extents.shape[1])):
        raise ValueError("Interval lengths, extents and matrix must describe the same replay")
    rate_atol = jnp.broadcast_to(jnp.asarray(rate_atol), (extents.shape[1],))
    inventory_atol = jnp.broadcast_to(jnp.asarray(inventory_atol), (matrix.shape[0],))
    delta = lumping.reconstruct(extents) - extents
    rate_error = delta / jnp.where(dt > 0, dt, 1)[:, None]
    inventory_error = jnp.cumsum(delta @ matrix.T, axis=0)
    passed = (lumping.valid & jnp.all(jnp.isfinite(dt) & (dt > 0))
              & jnp.all(jnp.isfinite(rate_atol) & (rate_atol >= 0))
              & jnp.all(jnp.isfinite(inventory_atol) & (inventory_atol >= 0))
              & jnp.all(jnp.abs(rate_error) <= rate_atol)
              & jnp.all(jnp.abs(inventory_error) <= inventory_atol))
    return LumpingReplay(passed, rate_error, inventory_error)


def make_lumped_source(lumping, stoichiometry, retained_rates):
    """Freeze a valid map and construct a chemical RHS evaluating only retained rates.

    retained_rates(t, state, parameters, indices) must return one scalar per
    index, in the supplied original reaction order. Pass transport separately.
    Construct on the host after validation, then JIT the returned callable.
    """
    if not bool(lumping.valid):
        raise ValueError("Cannot use a failed rate fit")
    indices = tuple(int(i) for i in np.flatnonzero(lumping.retained))
    matrix = jnp.asarray(stoichiometry)
    if matrix.ndim != 2 or matrix.shape[1] != lumping.retained.size:
        raise ValueError("Stoichiometry must match the original reaction order")
    effective = lumping.effective_stoichiometry(matrix)[:, np.asarray(indices, dtype=int)]

    def chemical_source(t, state, parameters):
        rates = jnp.asarray(retained_rates(t, state, parameters, indices))
        if rates.shape != (len(indices),):
            raise ValueError("Return one rate per retained index, in the supplied order")
        return effective @ rates
    return chemical_source
