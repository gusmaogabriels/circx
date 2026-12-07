"""Continuous MUSCL finite-volume transport for the full TCAT model.

This extracts the continuous FV v2 experimental operator. It is not the
original nodal upwind2 operator. Chemistry belongs to :mod:`tcat_full`.
Only reconstructed face concentrations are retracted; differential states
and reaction rates are never clipped or replaced by equilibrium values.

Geometry is static and uniform. A live constitutive callback may depend on
temperature, parameters, state and forcing, but must supply spatially uniform
coefficients. This module supplies neither a nonuniform flow law nor an energy
equation. The limiter and face retraction are piecewise differentiable; this
source extraction does not qualify trajectory sensitivities or inverse fits.
"""
from __future__ import annotations

from math import isfinite
from numbers import Integral

import jax.numpy as jnp


def raw_faces(c_full, *, reconstruction="muscl-mc"):
    """Frozen v2 MC face reconstruction, before physical-domain retraction."""
    c_full = jnp.asarray(c_full)
    if reconstruction == "donor-cell":
        return c_full[:-1]
    if reconstruction != "muscl-mc":
        raise ValueError("unknown reconstruction")
    delta = jnp.diff(c_full, axis=0)

    def mc(a, b):
        magnitude = jnp.minimum(.5 * jnp.abs(a + b),
                                jnp.minimum(2. * jnp.abs(a), 2. * jnp.abs(b)))
        return jnp.where(a * b > 0., jnp.sign(a) * magnitude, 0.)

    # The inlet face is at dz/2. Its limited one-sided derivative preserves
    # the original v2 boundary reconstruction, including its branch choices.
    boundary_raw = 1.5 * delta[0] - .5 * delta[1]
    boundary = jnp.where(delta[0] * boundary_raw > 0.,
                         jnp.sign(delta[0]) * jnp.minimum(2. * jnp.abs(delta[0]),
                                                         jnp.abs(boundary_raw)), 0.)
    slopes = jnp.vstack((boundary[None, :], mc(delta[:-1], delta[1:])))
    return c_full[:-1] + .5 * slopes


def project_faces(raw, weight, concentration_total, *, inert_margin_fraction=1e-12):
    """Continuous positive-part/radial retraction of face values only.

    With ``cap=(1-margin)*total``, return ``p*cap/max(cap,p@weight)`` for
    ``p=max(raw,0)``. This is the identity inside the capped physical simplex,
    not a Euclidean projection. The explicit margin regularizes the numerical
    face flux near zero inert inventory; it does not change accepted states.
    """
    if not 0. < inert_margin_fraction < 1.:
        raise ValueError("explicit inert face margin must lie in (0,1)")
    raw = jnp.asarray(raw)
    positive = jnp.maximum(raw, 0.)
    cap = jnp.asarray(concentration_total * (1. - inert_margin_fraction), dtype=raw.dtype)
    scale = cap / jnp.maximum(cap, positive @ weight)
    return positive * scale[:, None], scale


def reconstruct_faces(c_full, weight, concentration_total, *, reconstruction="muscl-mc",
                      inert_margin_fraction=1e-12):
    raw = raw_faces(c_full, reconstruction=reconstruction)
    return project_faces(raw, weight, concentration_total,
                         inert_margin_fraction=inert_margin_fraction)[0]


def _scalar(value, name, dtype):
    value = jnp.asarray(value, dtype=dtype)
    if value.shape != ():
        raise ValueError(name + " must be a spatially uniform scalar")
    return value


def _constant_coefficients(operators, ng):
    """Snapshot explicit isothermal metadata, never fitted parameter values."""
    fixed_temperature = float(operators["temperature_K"])
    if not isfinite(fixed_temperature) or fixed_temperature <= 0:
        raise ValueError("fixed temperature must be positive and finite")
    dispersion = tuple(float(v) for v in operators["dispersion"])
    if len(dispersion) != ng or any(not isfinite(v) or v < 0 for v in dispersion):
        raise ValueError("one finite nonnegative dispersion per species required")
    values = {name: float(operators[name]) for name in (
        "superficial_velocity", "concentration_total", "injector_fraction",
        "inert_feed_fraction")}
    if (any(not isfinite(v) for v in values.values())
            or values["superficial_velocity"] < 0
            or values["concentration_total"] <= 0
            or not 0 < values["injector_fraction"] <= 1
            or not 0 < values["inert_feed_fraction"] <= 1):
        raise ValueError("positive-flow constitutive domain required")

    def constitutive(t, z, temperature, gas, parameters, forcing):
        del t, z, gas, parameters, forcing
        return dict(values, dispersion=dispersion,
                    valid=jnp.all(jnp.asarray(temperature) == fixed_temperature))

    return constitutive


def build_fv_transport(bed, grid, operators, *, constitutive=None,
                       velocity="psu-variable", outlet="legacy-psu",
                       reconstruction="muscl-mc", inert_margin_fraction=1e-12):
    """Return a transport callback accepted by ``tcat_full.build_full_model``.

    ``constitutive(t, z, T, gas, p, forcing)`` is called on every evaluation.
    It returns ``dispersion`` with shape (gases,), scalar
    ``superficial_velocity``, ``concentration_total``, ``injector_fraction``,
    ``inert_feed_fraction``, and scalar boolean ``valid``. All coefficients
    remain live JAX values; no conversion of callback results to Python
    scalars, cached parameter values or inferred temperature law is used.
    A custom callback owns the validity of its constitutive assumptions.
    Spatially varying coefficients require a separately specified operator.

    Without a callback, coefficients are explicit isothermal metadata from
    ``operators``; supplied T must equal their fixed positive temperature.
    Changing T alone invalidates these frozen coefficients. ``psu-variable``
    uses u=us*total*inert_feed/inert at nodes and reconstructed faces; ``frozen``
    uses us. Only nonnegative flow is supported. Geometry and injector species
    identity are static; the injector fraction may be live.

    Node zero is prescribed, with dynamic control volumes on [dz/2,L].
    Interior widths are dz and the final width is dz/2. Legacy PSU copies the
    incoming advective flux at the outlet, giving zero last-row convection.
    ``physical-outflow`` explicitly selects u(L)*c(L)/void instead. Both use
    zero outlet diffusive flux. Neither choice is silently substituted.

    The returned callable has ``geometry`` and ``metadata`` dictionaries for
    inspection. Live coefficients and flux diagnostics are returned per call.
    This builder performs no integration and changes no JAX precision setting.
    """
    n = grid.n_nodes
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 3:
        raise ValueError("uniform FV grid requires an integer node count >=3")
    species = tuple(operators["species"])
    ng = len(species)
    if not ng or len(set(species)) != ng:
        raise ValueError("nonempty uniquely ordered gas species required")
    length, void = float(bed.length_m), float(bed.void_fraction)
    if not isfinite(length) or length <= 0 or not isfinite(void) or not 0 < void < 1:
        raise ValueError("positive length and void fraction in (0,1) required")
    if float(operators["void_fraction"]) != void:
        raise ValueError("bed and operator void fractions differ")
    if velocity not in ("frozen", "psu-variable"):
        raise ValueError("unsupported velocity mode")
    if outlet not in ("legacy-psu", "physical-outflow"):
        raise ValueError("outlet must be legacy-psu or physical-outflow")
    if outlet == "legacy-psu" and grid.outlet != "psu":
        raise ValueError("legacy PSU transport requires an original PSU outlet")
    if reconstruction not in ("muscl-mc", "donor-cell"):
        raise ValueError("unknown reconstruction")
    if not 0. < inert_margin_fraction < 1.:
        raise ValueError("explicit inert face margin must lie in (0,1)")
    injected = operators["injector_species"]
    if injected is not None and injected not in species:
        raise ValueError("injector species is absent")
    dz = length / (n - 1)
    widths = (dz,) * (n - 2) + (dz / 2.,)
    custom_constitutive = constitutive is not None
    if constitutive is None:
        constitutive = _constant_coefficients(operators, ng)
    if not callable(constitutive):
        raise TypeError("constitutive must be callable")

    def transport(t, z, temperature, c_full, parameters, forcing):
        c_full = jnp.asarray(c_full)
        if c_full.shape != (n, ng) or not jnp.issubdtype(c_full.dtype, jnp.floating):
            raise ValueError("full floating gas field must include prescribed inlet")
        supplied = constitutive(t, z, temperature, c_full, parameters, forcing)
        D = jnp.asarray(supplied["dispersion"], dtype=c_full.dtype)
        if D.shape != (ng,):
            raise ValueError("one spatially uniform dispersion per species required")
        us, total, fraction, inert_feed = (
            _scalar(supplied[name], name, c_full.dtype) for name in (
                "superficial_velocity", "concentration_total", "injector_fraction",
                "inert_feed_fraction"))
        declared_valid = jnp.asarray(supplied["valid"])
        if declared_valid.shape != () or declared_valid.dtype != jnp.dtype("bool"):
            raise ValueError("constitutive valid must be a scalar boolean")
        coefficient_valid = (declared_valid & jnp.all(jnp.isfinite(D)) & jnp.all(D >= 0)
                             & jnp.isfinite(us) & (us >= 0)
                             & jnp.isfinite(total) & (total > 0)
                             & jnp.isfinite(fraction) & (fraction > 0) & (fraction <= 1)
                             & jnp.isfinite(inert_feed) & (inert_feed > 0) & (inert_feed <= 1))
        # Preserve frozen-v2 static arithmetic for default Python metadata.
        # Custom values use the gas dtype before arithmetic, including if a
        # callback supplies integer-valued metadata alongside live parameters.
        weight_fraction = fraction if custom_constitutive else supplied["injector_fraction"]
        face_total = total if custom_constitutive else supplied["concentration_total"]
        weight = jnp.asarray([1. / weight_fraction if g == injected else 1.
                              for g in species], dtype=c_full.dtype)
        numerator = (us * total * inert_feed if custom_constitutive else
                     supplied["superficial_velocity"] * supplied["concentration_total"]
                     * supplied["inert_feed_fraction"])
        inert = total - c_full @ weight
        speed = (numerator / inert if velocity == "psu-variable"
                 else jnp.full((n,), us, dtype=c_full.dtype))
        raw_face = raw_faces(c_full, reconstruction=reconstruction)
        face_state, projection_scale = project_faces(
            raw_face, weight, face_total,
            inert_margin_fraction=inert_margin_fraction)
        face_inert = total - face_state @ weight
        face_speed = (numerator / face_inert if velocity == "psu-variable"
                      else jnp.full((n - 1,), us, dtype=c_full.dtype))
        adv = face_speed[:, None] * face_state / void
        out = adv[-1] if outlet == "legacy-psu" else speed[-1] * c_full[-1] / void
        adv = jnp.concatenate((adv, out[None, :]), axis=0)
        diff = -D[None, :] * jnp.diff(c_full, axis=0) / dz
        diff = jnp.concatenate((diff, jnp.zeros((1, ng), dtype=c_full.dtype)), axis=0)
        flux = adv + diff
        rhs = (flux[:-1] - flux[1:]) / jnp.asarray(widths, dtype=c_full.dtype)[:, None]
        valid = (coefficient_valid & jnp.all(jnp.isfinite(c_full))
                 & jnp.all(jnp.isfinite(rhs)) & jnp.all(inert > 0)
                 & jnp.all(face_inert > 0))
        return dict(gas_rhs=rhs, concentration_total=total, flux=flux,
                    advective_flux=adv, diffusive_flux=diff, inert=inert,
                    superficial_velocity=speed, face_superficial_velocity=face_speed,
                    face_state=face_state, face_inert=face_inert, raw_face_state=raw_face,
                    raw_face_inert=total - raw_face @ weight,
                    face_projection_scale=projection_scale,
                    face_projection_active=jnp.any(face_state != raw_face, axis=1),
                    weights=weight, dispersion=D, constitutive_valid=coefficient_valid,
                    valid=valid)

    transport.geometry = dict(dz=dz, widths=widths, void_fraction=void,
                              dynamic_domain=(dz / 2., length), species=species,
                              injector_species=injected)
    transport.metadata = dict(operator="fv-muscl-mc-continuous-domain-v2",
                              original_upwind2=False, outlet=outlet, velocity=velocity,
                              reconstruction=reconstruction,
                              inert_margin_fraction=inert_margin_fraction,
                              constitutive="live-uniform" if custom_constitutive
                              else "explicit-isothermal", chemistry_included=False)
    return transport
