"""Prepare static grid metadata once for the JAX transport kernel."""

from math import ceil
import jax.numpy as jnp
from circx.core.integration.transport import transport


def make_transport(bed, grid, ops, variable, *, adaptive_scheme=None, max_fraction=1.,
                   transport_budget=256, smooth=False):
    if grid.convection != "upwind2" or grid.outlet != "psu":
        raise ValueError(
            "limited transport requires the declared upwind2 grid with mirrored outlet"
        )
    h = ops["dt"] / 2
    dz = grid.spacing(bed.length_m)
    total = ops["concentration_total"]
    co = h * ops["superficial_velocity"] / (bed.void_fraction * dz)
    fo = h * jnp.asarray(ops["dispersion"]) / dz**2
    feed = ops["inert_feed_fraction"] if variable else None
    w = jnp.asarray(
        [
            1.0 / ops["injector_fraction"] if name == ops["injector_species"] else 1.0
            for name in ops["species"]
        ]
    )
    if adaptive_scheme is not None:
        from circx import adaptive_transport

        if not isinstance(transport_budget, int) or isinstance(transport_budget, bool) or transport_budget < 1:
            raise ValueError("transport_budget must be a positive integer")
        if not 1.0 / transport_budget <= max_fraction <= 1:
            raise ValueError("transport_budget cannot cover the interval at this max_fraction")

        def pilot(C, inlet):
            result = adaptive_transport(C / total, inlet / total, co, fo, w, feed,
                                        scheme=adaptive_scheme, max_fraction=max_fraction,
                                        budget=transport_budget)
            return result.state * total, result.success

        pilot.substeps = "adaptive"
        return pilot

    # Static substeps for AD. Size at the declared feed composition.
    # Every low stage is independently checked, even outside that envelope.
    maxco = co if feed is None else co / feed
    # Preserve the original 60% carrier margin for the two older examples.
    # The smooth upwind2 comparison uses the installed solver's feed schedule.
    if feed is not None and smooth != "smooth_upwind2":
        maxco = max(maxco, co * feed / 0.6**2)
    # The highest spatial frequency of the unlimited stencil has
    # eigenvalue -(4 Co + 4 Fo). Cover that mode separately from
    # the donor bound. This is a step choice, not a nonlinear proof.
    # One host decision during preparation. Reverse-mode AD needs a static trip count.
    sub = max(1, ceil((2 * maxco + 2 * float(jnp.max(fo))) / 0.85))

    if smooth:
        from circx import replay_transport

        schedule = jnp.full((sub,), 1.0 / sub, dtype=fo.dtype)

        def fixed(C, inlet):
            result = replay_transport(
                C / total, inlet / total, co, fo, w, feed,
                scheme="smooth_muscl" if smooth is True else smooth, schedule=schedule,
            )
            return result.state * total, result.success

        fixed.substeps = sub
        return fixed

    def half(C, inlet):
        result, valid = transport(C / total, inlet / total, co, fo, w, feed, substeps=sub)
        return result * total, valid

    half.substeps = sub
    return half
