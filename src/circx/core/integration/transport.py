"""Conservative second-order advection and species-dependent dispersion. All face transfers are integrated in time / grid spacing."""

from functools import partial

import jax
import jax.numpy as jnp

RESERVE = 1.0 - 1e-8
FLOOR = 1e-11


def protect(y, volume, low, high, weights, open_end=True):
    """Row j is a cell inventory. Faces i and i+1 bound cell i."""

    def divergence(f):
        return f[:-1] - f[1:] if open_end else jnp.roll(f, 1, axis=0) - f

    v = volume[:, None]
    base = y * v + divergence(low)
    # Carrier slack has the opposite weighted change from the reactive gases.
    # Keep a representable gap from the carrier boundary even in float32.
    guard = 8 * jnp.finfo(y.dtype).eps
    floor = max(FLOOR, guard)
    budget = jnp.column_stack((base, volume * (1 - floor) - base @ weights))
    delta = high - low
    aug = jnp.column_stack((delta, -(delta @ weights)))
    left = aug[:-1] if open_end else jnp.roll(aug, 1, axis=0)
    right = aug[1:] if open_end else aug
    debit = jnp.maximum(-left, 0.0) + jnp.maximum(right, 0.0)
    # Safe denominator in both branches is essential for reverse-mode AD.
    limit = min(RESERVE, 1.0 - guard) * budget
    cap = jnp.where(debit <= limit, 1.0, limit / jnp.where(debit > 0.0, debit, 1.0))
    # The left face can only drain the cell if its correction is negative.
    lcap = jnp.min(jnp.where(left < 0.0, cap, 1.0), axis=1)
    rcap = jnp.min(jnp.where(right > 0.0, cap, 1.0), axis=1)
    if open_end:
        alpha = jnp.minimum(jnp.r_[1.0, rcap], jnp.r_[lcap, 1.0])
        # Equal outgoing and incoming advective flux at the mirrored end.
        alpha = alpha.at[-2:].set(jnp.min(alpha[-2:]))
        # If the first internal correction is suppressed, also restrict
        # the centred inlet closure. Otherwise pure advection into an
        # empty bed can stall with zero flux through both faces.
        alpha = alpha.at[0].set(jnp.minimum(alpha[0], alpha[1]))
    else:
        alpha = jnp.minimum(rcap, jnp.roll(lcap, -1))
    corrected = alpha[:, None] * delta
    new = (base + divergence(corrected)) / v
    ok = (
        jnp.all(budget >= 0.0)
        & jnp.all(jnp.isfinite(new))
        & jnp.all(new >= 0.0)
        & jnp.all(new @ weights < 1.0)
        & jnp.all((alpha >= 0.0) & (alpha <= 1.0))
    )
    return new, ok, low + corrected, alpha


def muscl_faces(c, weights=None, total=None):
    """Positive-flow minmod reconstruction with optional inert headroom.

    Face i is supplied by node i. Each reconstructed component lies between
    adjacent concentrations. Limit their combined increment if it would consume
    over half of the donor's implicit inert. A zero interior component cannot
    produce an outgoing species flux.
    The boundary faces use their prescribed or upstream nodal values.
    """
    jumps = c[1:] - c[:-1]
    left, right = jumps[:-1], jumps[1:]
    same_direction = jnp.sign(left) == jnp.sign(right)
    change = jnp.where(same_direction, jnp.sign(left) * jnp.minimum(abs(left), abs(right)), 0.)
    increment = .5 * change
    if weights is not None:
        headroom = .5 * jnp.maximum(total - c[1:-1] @ weights, 0.)
        increment_sum = increment @ weights
        limit = increment_sum > headroom
        scale = jnp.where(limit, headroom / jnp.where(limit, increment_sum, 1.), 1.)
        increment = scale[:, None] * increment
    interior = c[1:-1] + increment
    return jnp.concatenate((c[:1], interior, c[-1:]), axis=0)


def _smooth_increment(a, b):
    """Half a regularized harmonic slope, C2 across zero and slope ties.

    a and b are jumps in flux per unit Courant number. On either axis the
    nonzero branch vanishes at least cubically. Keep the inactive denominator
    safe for both forward and reverse differentiation.
    """
    eps = 1e-7
    same = ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))
    s = jnp.where(same, a + b, 0.0)

    def gate(x):
        return x**2 / (x**2 + eps**2)

    return (a * b) * (s / (s**2 + eps**2)) * gate(a) * gate(b)


def _upwind_increment(a, b):
    """Twice continuously differentiable limiter on the upstream increment.

    The unlimited second-order correction is a/2. Keep it on resolved,
    monotone ramps with sufficient downstream headroom. At a sign change
    return zero. The quintic has zero first and second derivatives at both
    ends. On [0, 1] the quintic is at most 1.2t, so the correction
    is bounded by half the upstream jump and 0.9 of the downstream jump.
    """
    eps = 1e-7

    def ramp(t):
        t = jnp.minimum(t, 1.0)
        return t**3 * (10.0 + t * (6.0 * t - 15.0))

    same = ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))
    ratio = 1.5 * jnp.abs(b) / jnp.sqrt(a**2 + eps**2)
    # The extra gate removes the kink as the upstream jump crosses zero.
    return jnp.where(same, 0.5 * a * ramp(jnp.abs(a) / eps) * ramp(ratio), 0.0)


def _carrier_factor(r):
    """C2 multiplier with 0 < f <= 1 and r*f <= 1 for positive r."""
    # 1 + (r - 1/2)^3 >= r for r >= 1/2. Use the reciprocal
    # form to keep large ratios from overflowing in single precision.
    x = jnp.maximum(r - 0.5, 0.0)
    small = x <= 1.0
    cube = jnp.where(small, x, 0.0) ** 3
    inverse = (1.0 / jnp.where(small, 1.0, x)) ** 3
    return jnp.where(small, 1.0 / (1.0 + cube), inverse / (1.0 + inverse))


def _open_reconstruction(flux, increment):
    # The inlet and the last donor have zero slope. Repeat the last
    # advective face so the outlet half-cell sees no convection.
    jump = jnp.diff(flux[:-1], axis=0)
    slope = jnp.zeros_like(flux).at[1:-2].set(increment(jump[:-1], jump[1:]))
    return flux.at[-1].set(flux[-2]), slope


def smooth_upwind2_faces(flux):
    """Spatial limit of the open smooth_upwind2 stage on an interior carrier domain.

    Supply mole fraction times local velocity divided by reference velocity,
    including the inlet. The finite-step carrier budget belongs to the explicit
    stage. An implicit integrator must check its own accepted states.
    """
    donor, correction = _open_reconstruction(flux, _upwind_increment)
    return donor + correction


def _smooth_stage(y, inlet, co, fo, weights, carrier_feed, increment):
    """Conservative C2 fluxes on the feasible, fixed-schedule branch."""
    z = y if inlet is None else jnp.vstack((inlet, y))
    flux = z if carrier_feed is None else z * (carrier_feed / (1 - z @ weights))[:, None]
    volume = jnp.ones(len(y), dtype=y.dtype)
    if inlet is None:
        jump = flux - jnp.roll(flux, 1, axis=0)
        slope = increment(jump, jnp.roll(jump, -1, axis=0))
        donor = flux
        gradient = jnp.roll(z, -1, axis=0) - z
    else:
        donor, slope = _open_reconstruction(flux, increment)
        gradient = jnp.vstack((jnp.diff(z, axis=0), jnp.zeros_like(z[:1])))
        volume = volume.at[-1].set(0.5)

    def divergence(f):
        return jnp.roll(f, 1, axis=0) - f if inlet is None else f[:-1] - f[1:]

    # Smooth upper bound on all Fourier numbers, including coincident ones.
    common = 1e-7 * jax.scipy.special.logsumexp(fo / 1e-7)
    low = co * donor - common * gradient
    base = volume[:, None] * y + divergence(low)
    reserve = max(FLOOR, 8 * jnp.finfo(y.dtype).eps)
    budget = volume * (1 - reserve) - base @ weights
    # Each cell may spend half its remaining carrier on each adjacent face.
    # A positive correction consumes carrier on the right, a negative on the left.
    safe = jnp.where(budget > 0, budget, 1.0)
    cost = 2 * ((co * slope + (common - fo) * gradient) @ weights)
    if inlet is None:
        alpha = _carrier_factor(cost / jnp.roll(safe, -1)) * _carrier_factor(-cost / safe)
    else:
        alpha = jnp.r_[_carrier_factor(cost[:-1] / safe), 1.0] * jnp.r_[
            1.0, _carrier_factor(-cost[1:] / safe)
        ]
    blend = alpha[:, None]
    net = co * (donor + blend * slope) - (fo + (1 - blend) * (common - fo)) * gradient
    new = y + divergence(net) / volume[:, None]
    ok = (jnp.all(budget > 0) & jnp.all(jnp.isfinite(new) & (new >= 0))
          & jnp.all(new @ weights < 1))
    return new, ok, net, alpha


def stage(y, inlet, co, fo, weights, carrier_feed=None, *, scheme="upwind2"):
    """Forward Euler in mole fractions. inlet=None selects periodic faces."""
    if scheme == "smooth_centred":
        return _smooth_stage(y, inlet, co, fo, weights, carrier_feed,
                             lambda a, b: _upwind_increment(b, a))
    if scheme == "smooth_upwind1":
        return _smooth_stage(y, inlet, co, fo, weights, carrier_feed,
                             lambda a, b: jnp.zeros_like(a))
    if scheme in ("smooth_muscl", "smooth_upwind2"):
        increment = _upwind_increment if scheme == "smooth_upwind2" else _smooth_increment
        return _smooth_stage(y, inlet, co, fo, weights, carrier_feed, increment)
    z = jnp.vstack((inlet, y)) if inlet is not None else y
    speed = co if carrier_feed is None else co * carrier_feed / (1.0 - z @ weights)[:, None]
    adv = speed * z
    if scheme not in ("muscl", "upwind2", "upwind1"):
        raise ValueError("choose upwind1, upwind2, muscl, smooth_upwind1, smooth_centred, smooth_muscl or smooth_upwind2")
    volume = jnp.ones(len(y), dtype=y.dtype)
    if inlet is None:
        jump = jnp.roll(z, -1, axis=0) - z
        low = adv - jnp.max(fo) * jump
        if scheme == "muscl":
            face = muscl_faces(jnp.concatenate((adv[-1:], adv, adv[:1])))[1:-1]
        elif scheme == "upwind1":
            face = adv
        else:
            face = adv + 0.5 * (adv - jnp.roll(adv, 1, axis=0))
        high = face - fo * jump
    else:
        jump = z[1:] - z[:-1]
        low = adv[:-1] - jnp.max(fo) * jump
        if scheme == "muscl":
            # Reconstruct the transported flux. The last donor has a mirrored
            # neighbour, hence zero slope independent of the outlet velocity.
            face = muscl_faces(adv[:-1])
        elif scheme == "upwind1":
            face = adv[:-1]
        else:
            # Centre the derivative at node one using the inlet and node two.
            face = jnp.vstack((1.5 * adv[1] - 0.5 * adv[2],
                               adv[1:-1] + 0.5 * (adv[1:-1] - adv[:-2])))
        high = face - fo * jump
        # Half-volume outlet, zero diffusive exit and zero convective divergence there.
        low = jnp.vstack((low, adv[-2]))
        high = jnp.vstack((high, face[-1]))
        volume = volume.at[-1].set(0.5)
    return protect(y, volume, low, high, weights, inlet is not None)


def rk2(y, inlet, co, fo, weights, carrier_feed=None):
    a, ok1, f1, alpha1 = stage(y, inlet, co, fo, weights, carrier_feed)
    b, ok2, f2, alpha2 = stage(a, inlet, co, fo, weights, carrier_feed)
    return 0.5 * (y + b), ok1 & ok2, 0.5 * (f1 + f2), jnp.minimum(alpha1, alpha2)


def _prepare(y, inlet, courant, fourier, weights, carrier_feed):
    y, fourier, weights = map(jnp.asarray, (y, fourier, weights))
    if y.ndim != 2 or y.shape[0] < 2 or y.shape[1] < 1:
        raise ValueError("expected at least two cells and one species")
    if fourier.shape != y.shape[1:] or weights.shape != y.shape[1:]:
        raise ValueError("expected one Fourier number and weight per species")
    if inlet is not None and jnp.shape(inlet) != y.shape[1:]:
        raise ValueError("expected one inlet value per species")
    if jnp.ndim(courant) or (carrier_feed is not None and jnp.ndim(carrier_feed)):
        raise ValueError("expected scalar Courant number and carrier fraction")
    if inlet is not None:
        inlet = jnp.asarray(inlet)
    arrays = [y, courant, fourier, weights]
    dtype = jnp.result_type(*arrays, *[a for a in (inlet, carrier_feed) if a is not None], 0.0)
    if dtype not in (jnp.float32, jnp.float64):
        raise TypeError("transport needs real float32 or float64 arrays")
    y, courant, fourier, weights = (jnp.asarray(x, dtype=dtype) for x in arrays)

    def feasible(z):
        return jnp.all(jnp.isfinite(z) & (z >= 0.0)) & jnp.all(z @ weights < 1.0)

    valid = (
        feasible(y)
        & jnp.isfinite(courant)
        & (courant >= 0.0)
        & jnp.all(jnp.isfinite(fourier) & (fourier >= 0.0))
        & jnp.all(jnp.isfinite(weights) & (weights > 0.0))
    )
    if inlet is not None:
        inlet = jnp.asarray(inlet, dtype=dtype)
        valid = valid & feasible(inlet)
    if carrier_feed is not None:
        carrier_feed = jnp.asarray(carrier_feed, dtype=dtype)
        valid = valid & (carrier_feed > 0.0) & (carrier_feed <= 1.0)
    return y, inlet, courant, fourier, weights, carrier_feed, valid


@partial(jax.jit, static_argnames=("substeps",))
def transport(y, inlet, courant, fourier, weights, carrier_feed=None, *, substeps=1):
    """Advance a normalized field and return the state and a validity flag.

    The field has shape (cells, species). Use inlet=None for periodic faces or
    a prescribed inlet vector for a mirrored, half-volume final cell. Courant
    and species Fourier numbers span the requested interval. Positive weights
    define the complementary fraction 1 - y @ weights. If provided, carrier_feed
    rescales speed by the ratio of inlet to local complementary fraction.

    Substeps is a static positive integer. All physical inputs are dynamic.
    Reject a false flag even when the last state looks physical. The limiter
    is piecewise differentiable. At switches AD follows the active branch.
    """
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive static integer")
    y, inlet, courant, fourier, weights, carrier_feed, valid = _prepare(
        y, inlet, courant, fourier, weights, carrier_feed)
    co, fo = courant / substeps, fourier / substeps

    def step(_, carry):
        state, passed = carry
        new, ok, _, _ = rk2(state, inlet, co, fo, weights, carrier_feed)
        return new, passed & ok

    return jax.lax.fori_loop(0, substeps, step, (y, valid))
