"""Fixed coordinates for fitting reversible kinetics. Rates use dimensionless activities."""

from math import fsum, isfinite

import jax.numpy as jnp


def reference_temperature(temperatures):
    """Harmonic mean for equally weighted observations in inverse temperature."""
    values = tuple(map(float, temperatures))
    if not values or not all(isfinite(t) and t > 0 for t in values):
        raise ValueError("supply positive finite temperatures in kelvin")
    return len(values) / fsum(1 / t for t in values)


def centered_log_rate(offset, barrier, temperature, reference, *, log_prefactor_ratio=0.0):
    """Return ln(k(T)/k_ref) for an independent direction, with k_ref fixed.

    offset = ln(k(reference)/k_ref), barrier = E/(R reference).
    For TST use activation enthalpy and ln(nu(T)/nu(reference)) as the
    prefactor correction. Temperatures must be positive. No log of a state
    or a signed net rate is taken.
    """
    t, t0 = jnp.asarray(temperature), jnp.asarray(reference)
    valid = (t > 0) & (t0 > 0) & jnp.isfinite(t) & jnp.isfinite(t0)
    return jnp.where(valid, offset + barrier * ((t - t0) / t) + log_prefactor_ratio, jnp.nan)


def reversible_pair(log_forward, log_equilibrium):
    """Compute both coefficients from log values on the same standard-state basis."""
    return jnp.exp(log_forward), jnp.exp(log_forward - log_equilibrium)
