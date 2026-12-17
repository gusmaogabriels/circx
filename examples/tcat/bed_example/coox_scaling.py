"""Opt-in dimensionless coordinates for the declared CO oxidation inventory solver."""

from dataclasses import dataclass
from math import isfinite
from types import SimpleNamespace

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class _Coordinates:
    gas: float
    flux: tuple[float, ...]


def compile_scaled_coox(
    mech,
    bed,
    grid,
    operators,
    *,
    flux_references=None,
    limited=False,
    smooth=False,
    velocity="psu-variable",
    rate_basis="per-site",
    residual_atol=1e-10,
    iterations=40,
):
    """Build a dimensional-input solver with fixed internal scales.

    The default flux unit is one turnover per transit. Optionally supply
    four fixed positive per-site flux scales (1/s) for pairs 1, 2, 4, 5.
    The inlet speed defines the transit time. The supplied CN maps already
    act on ratios. Only the velocity correction needs a new spatial gradient.
    Step 3 must already be declared at equilibrium by the caller.

    solve(k, inlet, theta0, c0) returns concentrations, coverages and the
    largest residual in original units. solve.with_diagnostics adds step
    diagnostics. solve.outlet returns all outlet mole fractions.
    """
    from .tcat_declared import compile_axial_integrator

    if not jax.config.jax_enable_x64:
        raise ValueError("enable JAX x64 for scaled CO oxidation")
    length = float(bed.length_m)
    total = float(operators["concentration_total"])
    speed = float(operators["superficial_velocity"])
    eps = float(bed.void_fraction)
    sites = float(bed.site_density_mol_per_kg)
    bulk = float(bed.bulk_density_kg_per_m3)
    if rate_basis not in ("per-site", "per-catalyst-mass"):
        raise ValueError("unsupported rate_basis")
    if not all(isfinite(x) and x > 0 for x in (length, total, speed, eps, sites, bulk)):
        raise ValueError("positive bed, inventory and inlet velocity scales required")
    tau = length * eps / speed
    divisor = sites if rate_basis == "per-catalyst-mass" else 1.0
    if flux_references is None:
        flux_references = (1.0 / tau,) * 4
    refs = jnp.asarray(flux_references, dtype=float)
    flux = tau * refs
    if flux.shape != (4,) or not jnp.all(jnp.isfinite(flux) & (flux > 0)):
        raise ValueError("need four finite positive kinetic flux references")
    units = _Coordinates(total, tuple(map(float, jax.device_get(flux))))
    normalized_bed = SimpleNamespace(
        length_m=1.0,
        void_fraction=eps,
        site_density_mol_per_kg=1.0,
        bulk_density_kg_per_m3=bulk * sites / total,
    )
    ops = dict(
        operators,
        concentration_total=1.0,
        dt=operators["dt"] / tau,
        superficial_velocity=eps,
    )
    if not limited:
        ops["gradient"] = jnp.asarray(operators["gradient"]) * length
    if "dispersion" in ops:
        ops["dispersion"] = jnp.asarray(ops["dispersion"]) * tau / length**2
    kernel, outlet = compile_axial_integrator(
        mech,
        normalized_bed,
        grid,
        ops,
        velocity=velocity,
        rate_basis="per-site",
        residual_atol=residual_atol,
        iterations=iterations,
        _coordinates=units,
        limited=limited,
        smooth=smooth,
    )
    factors = (
        jnp.full(9, tau / divisor).at[4].set(1.0)
    )  # O2 dissociation K has no clock or catalyst-mass basis.

    divisors = jnp.concatenate((jnp.repeat(flux[:2], 2), jnp.ones(1), jnp.repeat(flux[2:], 2)))

    def inputs(k, inlet, theta0, c0):
        k = jnp.asarray(k)
        if k.shape != (9,):
            raise ValueError("expected nine CO oxidation slots")
        if jnp.iscomplexobj(k):
            raise TypeError("real coefficients required")
        scaled = k * factors
        normalized = scaled / divisors
        # A vanishing nonzero coefficient would silently change the mechanism.
        valid = jnp.all(jnp.isfinite(normalized) & ((k == 0) | (normalized > 0)))
        scaled = jnp.where(valid, scaled, jnp.nan)
        return scaled, jnp.asarray(inlet) / total, theta0, jnp.asarray(c0) / total

    def restore(result, c0):
        y, theta, worst, *diagnostics = result
        gas = y * total
        # Retain the exact supplied first row, including the rejection contract.
        gas = gas.at[0].set(jnp.where(jnp.isfinite(worst), jnp.asarray(c0), jnp.nan))
        return (gas, theta, worst, *diagnostics)

    @jax.jit
    def solve(k, inlet, theta0, c0):
        return restore(kernel(*inputs(k, inlet, theta0, c0)), c0)

    @jax.jit
    def diagnose(k, inlet, theta0, c0):
        return restore(kernel.with_diagnostics(*inputs(k, inlet, theta0, c0)), c0)

    @jax.jit
    def mole_fractions(k, inlet, theta0, c0):
        return outlet.all(*inputs(k, inlet, theta0, c0))

    @jax.jit
    def with_certificate(k, inlet, theta0, c0):
        y, worst = outlet.with_certificate(*inputs(k, inlet, theta0, c0))
        gas = (y * total).at[0].set(jnp.where(jnp.isfinite(worst), jnp.asarray(c0)[-1], jnp.nan))
        return gas, worst

    mole_fractions.with_certificate = with_certificate
    solve.outlet = mole_fractions
    solve.with_diagnostics = diagnose
    solve.contract = dict(
        kernel.contract,
        chemistry="coox-scaled",
        rate_basis=rate_basis,
        transit_seconds=tau,
        concentration_scale=total,
        flux_references=tuple(map(float, refs)),
    )
    return solve
