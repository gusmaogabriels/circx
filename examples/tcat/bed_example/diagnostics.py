"""Dimensionless checks for a synthetic switch and an oxygen-only local probe."""

import jax
import jax.numpy as jnp
import numpy as np


def transport_numbers(bed, grid, operators):
    """Use interstitial speed once and the duration of a single transport half-step."""
    eps = bed.void_fraction
    h = operators["dt"]
    dz = grid.spacing(bed.length_m)
    speed = operators["superficial_velocity"]
    total = operators["concentration_total"]
    sites = bed.site_density_mol_per_kg * bed.bulk_density_kg_per_m3
    refs = np.asarray([eps, h, dz, total, sites, speed])
    if not np.isfinite(refs).all() or min(refs[:-1]) <= 0 or eps >= 1 or speed < 0:
        raise ValueError("invalid bed or transport scale")
    if operators["void_fraction"] != eps:
        raise ValueError("void fractions disagree")
    u = speed / eps
    d = np.asarray(operators["dispersion"])
    if d.shape != (len(operators["species"]),) or not np.isfinite(d).all() or min(d) <= 0:
        raise ValueError("need a positive dispersion for each gas")
    return {
        "courant_half": u * h / (2 * dz),
        "fourier_half": d * h / (2 * dz**2),
        "peclet_cell": u * dz / d,
        "inventory_ratio": sites / (eps * total),
    }


def co2_response(k, h, rho, *, coupled, oxygen=0.18):
    """Linearize one backward Euler reaction step at a carbon-free inlet pulse.

    Use a clean surface, initial gas O2 fraction 'oxygen', and per-site rates.
    The unknown z is the ratio of O* coverage to the vacant fraction.
    """
    k = np.asarray(k, dtype=float)
    if k.shape != (9,) or not np.isfinite(k).all() or min(k) < 0 or k[4] <= 0:
        raise ValueError("expected nine nonnegative slots and positive K3")
    if not np.isfinite([h, rho, oxygen]).all() or h <= 0 or rho <= 0 or not 0 <= oxygen < 1:
        raise ValueError("invalid reaction step, inventory or oxygen fraction")
    inventory = rho if coupled else 0.0

    with jax.enable_x64():
        z = float(_oxygen_ratio(jnp.asarray(k), h, inventory, oxygen))
    if not np.isfinite(z):
        raise ArithmeticError("unresolved oxygen balance")
    vacancy = 1 / (1 + z + z**2 / k[4])
    # Linearized CO and CO2 surface balances, including CO readsorption.
    a = 1 + h * k[1] / (1 + inventory * h * k[0] * vacancy)
    c = h * k[6] * vacancy * a / (a + h * k[5] * z * vacancy)
    load = rho * h * k[8] * vacancy * (1 + c) / (1 + h * k[7] + c)
    return load, 1 / (1 + load) if coupled else 1 - load


@jax.jit
def _oxygen_ratio(k, h, inventory, oxygen):
    """Bisect the increasing oxygen balance on its nonnegative bracket."""
    def residual(z):
        b = z**2 / k[4]
        y = oxygen - inventory * (b + z / 2) / (1 + z + b)
        return (1 + h * k[3]) * b + z / 2 - h * k[2] * y

    def step(bounds):
        lo, hi = bounds
        mid = lo + 0.5 * (hi - lo)
        value = residual(mid)
        return jnp.where(value < 0, mid, lo), jnp.where(value < 0, hi, mid)

    def unresolved(bounds):
        lo, hi = bounds
        return hi - lo > 1e-20 + 4 * jnp.finfo(k.dtype).eps * hi

    upper = 2 * h * k[2] * oxygen
    lo, hi = jax.lax.while_loop(unresolved, step, (0., upper))
    z = lo + 0.5 * (hi - lo)
    return jnp.where(jnp.isfinite(residual(z)), z, jnp.nan)
