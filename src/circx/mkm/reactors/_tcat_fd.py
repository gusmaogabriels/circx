"""Limited nodal upwind2 transport for the full finite-rate TCAT model.

This changes the spatial operator near its lower-bound violation. It is not
unchanged upwind2, a finite-volume scheme, or a proof of time-step positivity.
Chemistry and all surface equations remain in ``tcat_full.build_full_model``.
"""
from __future__ import annotations

from math import isfinite
from numbers import Integral


def limited_gradient(full, gradient, dz, *, outlet="psu"):
    """Retain the original gradient exactly wherever its correction is inactive."""
    import jax.numpy as jnp

    original = gradient @ full
    q = 1.5 * full[1:] - .5 * full[:-1]
    positive = jnp.maximum(q, 0.)
    interior = (positive[1:] - positive[:-1]) / dz
    active_interior = (q[1:] < 0.) | (q[:-1] < 0.)
    left = .5 * (full[0] + full[1])
    right = .5 * (full[1] + full[2])
    right_limited = jnp.minimum(jnp.maximum(right, 0.),
                                2. * jnp.maximum(full[1], 0.))
    first = (right_limited - left) / dz
    proposal = jnp.vstack((first[None, :], interior))
    active = jnp.vstack(((right_limited != right)[None, :], active_interior))
    if outlet == "psu":
        active = active.at[-1].set(False)
    elif outlet != "convective":
        raise ValueError("Explicit PSU or convective outlet required")
    return dict(original=original, limited=jnp.where(active, proposal, original),
                active=active, raw_backward_reconstruction=q,
                first_incoming=left, first_outgoing=right,
                first_outgoing_limited=right_limited)


def build_fd_transport(bed, grid, operators, *, constitutive=None,
                       velocity="psu-variable"):
    """Build ``transport(t,z,T,gas,p,forcing)`` for ``build_full_model``.

    Geometry, porosity and species identities are static. A live constitutive
    callback has the same six arguments and returns uniform ``dispersion``
    (one value per gas), scalar ``superficial_velocity``, ``concentration_total``,
    ``injector_fraction``, ``inert_feed_fraction``, and scalar Boolean ``valid``.
    The callback is evaluated at every RHS call; nothing depending on p or T
    is converted to a Python scalar or cached. This is an explicit prescribed
    coefficient model, not an energy equation or a nonuniform flow closure.

    The default is the frozen isothermal model. Inactive transport entries use
    native TCAT arithmetic. Live coefficients use the equivalent split formula;
    bitwise parity with the native matrix assembly is not promised.
    """
    import jax.numpy as jnp
    from .tcat_full import _native_transport, _transport_coefficients

    n = grid.n_nodes
    species = tuple(operators["species"])
    ng = len(species)
    length, void = float(bed.length_m), float(bed.void_fraction)
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 3 or grid.convection != "upwind2" or grid.outlet not in ("psu", "convective"):
        raise ValueError("Limited FD requires upwind2, >=3 nodes and explicit outlet")
    if not ng or len(set(species)) != ng:
        raise ValueError("Nonempty uniquely ordered gas species required")
    if not isfinite(length) or length <= 0 or not 0 < void < 1:
        raise ValueError("Positive length and physical bed porosity required")
    if float(operators["void_fraction"]) != void:
        raise ValueError("Operator and bed porosity differ")
    if velocity not in ("psu-variable", "frozen"):
        raise ValueError("Unsupported velocity closure")
    if constitutive is not None and not callable(constitutive):
        raise TypeError("constitutive must be callable")
    gradient = tuple(tuple(float(v) for v in row) for row in operators["gradient"])
    if len(gradient) != n - 1 or any(len(row) != n or any(not isfinite(v) for v in row) for row in gradient):
        raise ValueError("Finite original gradient must have shape (nodes-1,nodes)")
    dz = length / (n - 1)
    unit_A, unit_b = _transport_coefficients((1.,) * ng, 0., grid, length, void)
    injected = operators["injector_species"]
    if injected is not None and injected not in species:
        raise ValueError("Injector species is absent")
    native = _native_transport(bed, grid, operators, species, velocity) if constitutive is None else None
    if constitutive is None:
        frozen = {k: float(operators[k]) for k in ("superficial_velocity",
                    "concentration_total", "injector_fraction", "inert_feed_fraction")}
        frozen['dispersion'] = tuple(float(v) for v in operators['dispersion'])
        fixed_T = float(operators['temperature_K'])
        if not isfinite(fixed_T) or fixed_T <= 0:
            raise ValueError("Positive fixed temperature required")

    def transport(t, z, T, gas, p, forcing):
        c = jnp.asarray(gas)
        if c.shape != (n, ng) or not jnp.issubdtype(c.dtype, jnp.floating):
            raise ValueError("Floating gas field must include prescribed inlet")
        coefficients = (dict(frozen, valid=jnp.all(jnp.asarray(T, c.dtype) == fixed_T))
                        if constitutive is None else constitutive(t, z, T, c, p, forcing))
        d = jnp.asarray(coefficients["dispersion"], dtype=c.dtype)
        scalars = [jnp.asarray(coefficients[k], dtype=c.dtype) for k in
                   ("superficial_velocity", "concentration_total", "injector_fraction", "inert_feed_fraction")]
        us, total, fraction, feed = scalars
        valid = jnp.asarray(coefficients["valid"])
        if d.shape != (ng,) or any(s.shape != () for s in scalars):
            raise ValueError("Uniform coefficients: dispersion[gas] and scalar flow/inventory required")
        if valid.shape != () or valid.dtype != jnp.dtype("bool"):
            raise ValueError("Constitutive valid must be scalar Boolean")
        weights = jnp.stack([1. / fraction if name == injected else jnp.asarray(1., c.dtype)
                            for name in species])
        G = jnp.asarray(gradient, dtype=c.dtype)
        if G.shape != (n - 1, n):
            raise ValueError("Original gradient shape mismatch")
        g = limited_gradient(c, G, dz, outlet=grid.outlet)
        non_inert = c @ weights
        inert = total - non_inert
        speed = us * total * feed / inert if velocity == "psu-variable" else jnp.full((n,), us, dtype=c.dtype)
        expansion = (-(c[1:] / void) * (speed[1:] / inert[1:] * (G @ non_inert))[:, None]
                     if velocity == "psu-variable" else jnp.zeros_like(c[1:]))
        A = jnp.asarray(unit_A, dtype=c.dtype) * d[:, None, None]
        b = jnp.asarray(unit_b, dtype=c.dtype) * d[:, None]
        diffusion = jnp.einsum("snm,ms->ns", A, c[1:]) + b.T * c[0]
        advection = -(speed[1:] / void)[:, None] * g["limited"]
        corrected = diffusion + advection + expansion
        if native is not None:
            original = native(t, z, T, c, p, forcing)["gas_rhs"]
        else:
            original = diffusion - (speed[1:] / void)[:, None] * g["original"] + expansion
        rhs = jnp.where(g["active"], corrected, original)
        valid = (valid & jnp.all(jnp.isfinite(d)) & jnp.all(d >= 0.)
                 & jnp.all(jnp.isfinite(jnp.stack(scalars))) & (us >= 0.) & (total > 0.)
                 & (fraction > 0.) & (fraction <= 1.) & (feed > 0.) & (feed <= 1.)
                 & jnp.all(inert > 0. if velocity == 'psu-variable' else inert >= 0.)
                 & jnp.all(jnp.isfinite(rhs)))
        return dict(**g, gas_rhs=rhs, concentration_total=total, inert=inert,
                    valid=valid, diffusion=diffusion, advection=advection,
                    expansion=expansion, superficial_velocity=speed)

    return transport
