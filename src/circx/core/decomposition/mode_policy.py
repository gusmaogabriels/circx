"""Experimental local mode policy for real, diagonalizable ODE Jacobians.

This component does not advance time or change species-bound constraints. It
reuses the moving spectral operators; the older generic CSP solver is unchanged.
Supply valid differential/conservation coordinates before applying it to a DAE.

For J = V diag(lam) V^-1 let Q_i = V_i (V^-1)_i. In the frozen affine model,
the remaining fast displacement is Q_i f (exp(lam_i s)-1)/lam_i. We bound its
absolute value *before summing modes*: |Q_i f/lam_i| for real negative roots,
twice that for complex roots. This prevents cancellation at one instant from
hiding a later transient. The bound is invariant to eigenvector rescaling;
within a repeated eigenspace different bases can give different conservative
bounds. Repeated roots and conjugate pairs cannot be split by the policy.

``rhs_change_bound`` is REQUIRED. The caller must bound, componentwise, the
departure d(s) = f(t+s, y+delta(s)) - f(t,y) - J delta(s) for 0 <= s <= h.
Each fast mode adds |Q_i| @ rhs_change_bound / (-Re(lam_i)) to its envelope.
Zero is justified for an autonomous affine ODE. Merely sampling f_t at the
start of a nonlinear/forced step does not establish this bound. An unknown
forcing horizon must be shortened or the full model used. Reassess at every
stage/forcing change; masks have no persistent eigenvector identities.

Exhaustion requires both rapid DECAY and a small combined displacement, with a
gap at the retained/exhausted boundary. Slow stable modes with small finite-h
displacement are labeled dormant, but remain in P_retained until an integrator
with a validated head reconstruction exists. Conservation and growing modes
remain active. This is a conservative policy, not the PyCSP G-Scheme algorithm.

The dense diagnostic costs O(n^3) storage for individual projectors and uses a
second eigendecomposition for differentiable operators. It is intended for
small controlled problems, not yet a scalable PDE implementation. Selection is
discrete. Operator first derivatives are supplied only away from policy
boundaries; no gradient-error bound or switch/event derivative is supplied.
"""
from enum import IntEnum

import jax
import jax.numpy as jnp

from .spectral import decaying_mode_operators


class PolicyStatus(IntEnum):
    OK = 0                  # includes a valid decision to retain every mode
    UNUSABLE_SPECTRUM = 1    # full dynamics fallback; not a reduced solve
    INVALID_INPUT = 2        # caller must reject the proposed configuration


@jax.custom_jvp
def _checked_derivative(x, smooth, boundary_signal):
    return x


@_checked_derivative.defjvp
def _checked_derivative_jvp(primals, tangents):
    x, smooth, _ = primals
    dx, _, dsignal = tangents
    # Keep a live path from every policy input. Otherwise stop_gradient in the
    # selector would turn an undefined amplitude-switch derivative into zero.
    return x, dx*jnp.where(smooth, 1., jnp.nan) + dsignal*jnp.where(smooth, 0., jnp.nan)


def _assess_spectrum(lam, V, Vi, f, scale, h, rhs_change_bound,
                     decay_cutoff, gap_ratio, condition_limit):
    """Undifferentiated policy algebra; separated for basis-rescaling controls."""
    n = len(lam)
    eps = jnp.finfo(f.dtype).eps
    mag = jnp.abs(lam)
    decay = -lam.real
    order = jnp.argsort(-mag)
    mag_ordered = mag[order]
    # Candidate k contains the k largest magnitudes. A valid boundary gap
    # prevents cutting a conjugate pair or repeated-magnitude cluster.
    ranks = jnp.argsort(order)
    masks = ranks[None, :] < jnp.arange(1, n+1)[:, None]
    lower = jnp.concatenate((mag_ordered[1:], jnp.zeros(1, dtype=f.dtype)))
    gap = mag_ordered / jnp.where(lower > 0, lower, 1.)
    gap = jnp.where(lower > 0, gap, jnp.inf)
    fast = decay*h > decay_cutoff
    eligible = jnp.all(~masks | fast[None, :], axis=1) & (gap >= gap_ratio)

    projectors = V.T[:, :, None] * Vi[:, None, :]
    amplitude = jnp.einsum('ijk,k->ij', projectors, f)
    # These real nonnegative envelopes bound the *whole* selected contribution.
    # Do not replace them by abs(sum(Q_i @ f / lam_i)).
    invmag = 1 / jnp.where(decay > 0, mag, 1.)
    phase = jnp.where(lam.imag == 0, 1., 2.)
    tail = jnp.abs(amplitude) * (phase*invmag)[:, None]
    forcing = (jnp.abs(projectors) @ rhs_change_bound) / jnp.where(
        decay > 0, decay, 1.)[:, None]
    envelope = tail + forcing
    candidate_bounds = masks.astype(f.dtype) @ envelope
    ratios = jnp.max(candidate_bounds / scale, axis=1)
    allowed = eligible & (ratios <= 1.)

    # Normalize columns before estimating conditioning: arbitrary eigenvector
    # scaling cannot by itself change fallback or classification.
    Vnorm = V / jnp.linalg.norm(V, axis=0)[None, :]
    condition = jnp.linalg.cond(Vnorm)
    usable = (jnp.all(jnp.isfinite(projectors)) & jnp.all(jnp.isfinite(envelope))
              & jnp.isfinite(condition) & (condition < condition_limit))
    count = jnp.where(usable, jnp.max(jnp.where(allowed, jnp.arange(1, n+1), 0)), 0)
    exhausted = ranks < count
    # This positive threshold reproduces exactly this prefix in the existing
    # spectral operator. For all-fast it sits safely below the weakest root.
    cutoffs = (mag_ordered + lower) / 2
    cutoff = cutoffs[jnp.maximum(count-1, 0)]

    # Dormancy is a separate slow-head diagnostic, never an algebraic constraint.
    # For stable roots, |integral exp(lam*s) ds| <= h, including complex pairs.
    dormant_candidates = (~exhausted & (decay > 1000*eps*jnp.max(mag))
                          & (mag*h < 1.))
    head = h*(jnp.abs(amplitude) + jnp.abs(projectors) @ rhs_change_bound)
    head_bound = jnp.sum(jnp.where(dormant_candidates[:, None], head, 0.), axis=0)
    head_ratio = jnp.max(head_bound / scale)
    dormant = dormant_candidates & (head_ratio <= 1.) & usable

    # Conservatively exclude any nearby decision boundary, including amplitude
    # and gap boundaries absent from the original eigenvalue-only operator.
    margins = jnp.array([
        jnp.min(jnp.abs(decay*h-decay_cutoff))/decay_cutoff,
        jnp.min(jnp.abs(gap-gap_ratio))/gap_ratio,
        jnp.min(jnp.where(eligible, jnp.abs(ratios-1.), jnp.inf)),
        jnp.abs(head_ratio-1.), jnp.min(jnp.abs(mag*h-1.)),
        jnp.abs(condition-condition_limit)/condition_limit,
    ])
    margin = jnp.min(margins)
    bound = jnp.sum(jnp.where(exhausted[:, None], envelope, 0.), axis=0)
    return dict(exhausted=exhausted, dormant=dormant,
                active=~(exhausted | dormant), n_exhausted=count,
                n_dormant=jnp.sum(dormant), n_active=jnp.sum(~(exhausted | dormant)),
                displacement_bound=bound, dormant_bound=head_bound,
                candidate_ratios=ratios, candidate_eligible=eligible,
                cutoff=cutoff, condition=condition, usable=usable,
                decision_margin=margin, smooth=usable & (margin > 1000*eps),
                eigenvalues=lam)


def mode_policy(J, f, y, h, *, rhs_change_bound, atol=1e-6, rtol=1e-3,
                decay_cutoff=1., gap_ratio=4., condition_limit=1e6):
    """Return local classifications, diagnostics, P_retained and F_exhausted.

    Scale is ``atol + rtol*abs(y)`` componentwise (atol positive, rtol >= 0).
    h and all policy thresholds must be finite positive scalars, gap_ratio > 1,
    and 1 < condition_limit <= 1e8 (the spectral operator's hard limit).
    Scalars or state-shaped tolerances are accepted. All other vectors are (n,).
    Shape/type mistakes raise; invalid numeric inputs return INVALID_INPUT.
    An unusable eigenbasis returns I, 0 with UNUSABLE_SPECTRUM. A valid policy
    retaining all modes returns OK. Dormant directions remain in P_retained.
    Masks index the returned (unsorted) eigenvalues, not physical species.
    ``n_retained = n - n_exhausted`` includes the dormant diagnostic directions.
    ``candidate_ratios`` index prefixes ordered by decreasing magnitude;
    ``dormant_bound`` is the combined bound of all slow dormancy candidates,
    including when that bound is too large to label any of them dormant.

    Diagnostic values/masks are stop_gradient. P and F carry changing-J first
    derivatives on a fixed policy branch, not derivatives of discrete membership.
    ``smooth`` is only a local differentiability flag, not sensitivity accuracy.
    This function is compatible with jit/vmap; enable float64 for the controls.
    """
    J, f, y = map(jnp.asarray, (J, f, y))
    if J.ndim != 2 or J.shape[0] != J.shape[1] or not J.shape[0]:
        raise ValueError('J must be a nonempty square matrix')
    if not jnp.issubdtype(J.dtype, jnp.floating):
        raise TypeError('J must have a real floating dtype')
    n = J.shape[0]
    bound = jnp.asarray(rhs_change_bound)
    for name, value in [('f', f), ('y', y), ('rhs_change_bound', bound)]:
        if value.shape != (n,):
            raise ValueError(f'{name} must have shape ({n},)')
        if jnp.iscomplexobj(value):
            raise TypeError(f'{name} must be real')
    for name, value in [('h', h), ('decay_cutoff', decay_cutoff),
                        ('gap_ratio', gap_ratio), ('condition_limit', condition_limit)]:
        if jnp.ndim(value) != 0 or jnp.iscomplexobj(value):
            raise ValueError(f'{name} must be a real scalar')
    for name, value in [('atol', atol), ('rtol', rtol)]:
        if jnp.shape(value) not in [(), (n,)] or jnp.iscomplexobj(value):
            raise ValueError(f'{name} must be a real scalar or shape ({n},)')
    original_J = J
    boundary_signal = sum(jnp.sum(jnp.asarray(value, dtype=J.dtype)) for value in
                          (J, f, y, h, bound, atol, rtol, decay_cutoff, gap_ratio, condition_limit))
    J, f, y, h, bound, atol, rtol, decay_cutoff, gap_ratio, condition_limit = (
        jax.tree_util.tree_map(lambda x: jax.lax.stop_gradient(jnp.asarray(x, dtype=J.dtype)),
                              (J, f, y, h, bound, atol, rtol, decay_cutoff,
                               gap_ratio, condition_limit)))
    scale = atol + rtol*jnp.abs(y)
    valid = (jnp.all(jnp.isfinite(J)) & jnp.all(jnp.isfinite(f))
             & jnp.all(jnp.isfinite(y)) & jnp.all(jnp.isfinite(bound))
             & jnp.all(bound >= 0) & jnp.all(jnp.isfinite(scale))
             & jnp.all(jnp.isfinite(atol)) & jnp.all(atol > 0)
             & jnp.all(jnp.isfinite(rtol)) & jnp.all(rtol >= 0)
             & jnp.isfinite(h) & (h > 0)
             & jnp.isfinite(decay_cutoff) & (decay_cutoff > 0)
             & jnp.isfinite(gap_ratio) & (gap_ratio > 1)
             & jnp.isfinite(condition_limit) & (condition_limit > 1)
             & (condition_limit <= 1e8))
    # Avoid sending NaNs/Infs to LAPACK; invalid data remains an explicit failure.
    safe_J = jnp.where(jnp.all(jnp.isfinite(J)), J, -jnp.eye(n, dtype=J.dtype))
    lam, V = jnp.linalg.eig(safe_J)
    Vi = jnp.linalg.solve(V, jnp.eye(n, dtype=V.dtype))
    result = _assess_spectrum(lam, V, Vi, f, scale, h, bound,
                              decay_cutoff, gap_ratio, condition_limit)
    usable = valid & result['usable']
    exhausted = result['exhausted'] & usable
    dormant = result['dormant'] & usable
    result.update(exhausted=exhausted, dormant=dormant,
                  active=~(exhausted | dormant), n_exhausted=jnp.sum(exhausted),
                  n_dormant=jnp.sum(dormant), n_active=jnp.sum(~(exhausted | dormant)),
                  usable=usable, smooth=result['smooth'] & usable,
                  status=jnp.where(~valid, int(PolicyStatus.INVALID_INPUT), jnp.where(
                      usable, int(PolicyStatus.OK), int(PolicyStatus.UNUSABLE_SPECTRUM))),
                  horizon=h, scale=scale)
    P, F = jax.lax.cond(
        usable & jnp.any(exhausted),
        lambda _: decaying_mode_operators(original_J, jnp.ones((), dtype=J.dtype), result['cutoff']),
        lambda _: (jnp.eye(n, dtype=J.dtype), jnp.zeros_like(original_J)),
        operand=None)
    # The existing spectral component also checks real leakage. Treat an
    # operator rejection as a full-model fallback, never expose NaN primals.
    operators_ok = jnp.all(jnp.isfinite(P)) & jnp.all(jnp.isfinite(F))
    result['P_retained'] = _checked_derivative(
        jnp.where(operators_ok, P, jnp.eye(n, dtype=J.dtype)), result['smooth'] & operators_ok,
        boundary_signal)
    result['F_exhausted'] = _checked_derivative(
        jnp.where(operators_ok, F, jnp.zeros_like(original_J)), result['smooth'] & operators_ok,
        boundary_signal)
    result['exhausted'] = exhausted & operators_ok
    result['dormant'] = dormant & operators_ok
    result['active'] = ~(result['exhausted'] | result['dormant'])
    result['n_exhausted'] = jnp.sum(result['exhausted'])
    result['n_dormant'] = jnp.sum(result['dormant'])
    result['n_active'] = jnp.sum(result['active'])
    result['n_retained'] = n-result['n_exhausted']
    result['usable'] = usable & operators_ok
    result['smooth'] &= operators_ok
    result['status'] = jnp.where(valid & ~operators_ok, int(PolicyStatus.UNUSABLE_SPECTRUM), result['status'])
    result['displacement_bound'] = jnp.where(
        result['usable'], result['displacement_bound'], jnp.full(n, jnp.nan, dtype=J.dtype))
    return result
