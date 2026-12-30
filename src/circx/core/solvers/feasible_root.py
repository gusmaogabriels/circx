"""Feasible damped Newton roots with exact implicit derivatives.

The damping proposal uses directional curvature; each of forty default updates
still evaluates one full step and thirteen damped trials. An accepted trial
must be finite, feasible and strictly improve the fixed scaled residual norm.
The final implicit-root gate independently checks the supplied residual bounds.
"""
from numbers import Integral

import jax
import jax.numpy as jnp
from circx.core.solvers.implicit_root import implicit_root


def _trial_candidates(residual, x, value, jacobian, delta, scales):
    """Fourteen trials: the full Newton step and thirteen binary dampings.

    The first residual evaluation estimates directional nonlinear curvature.
    For a quadratic residual, exactly in real arithmetic,
        r(x+a*d) = (1-a)*r + a*e + a*a*c,
    where e=r+J*d and c=r(x+d)-e. If ||e||<||r||, any positive
    a <= (||r||-||e||)/(2*||c||) gives a strict norm decrease. Norms
    use the caller's unchanged fixed scaled infinity norm.

    This is a damping proposal, not a root/accuracy certificate. Floating
    arithmetic and nonquadratic residuals still face the ORIGINAL finite,
    admissible, strict-merit test below. An unusable estimate falls back to
    the original fourteen binary fractions. No extra trial or iteration is
    allocated; the full-step residual is reused rather than evaluated twice.
    """
    full = x + delta
    full_value = residual(full)
    linear_defect = value + jacobian @ delta
    remainder = full_value - linear_defect
    norm = lambda r: jnp.max(jnp.abs(r/scales))
    score, linear_score, curvature = norm(value), norm(linear_defect), norm(remainder)
    margin = score-linear_score
    usable = (jnp.isfinite(score) & jnp.isfinite(linear_score)
              & jnp.isfinite(curvature) & (margin > 0) & (curvature > 0))
    # Bounded numerator avoids overflow in the ratio. Both fallback operands
    # are finite, including when a mapped lane has a nonfinite full trial.
    numerator = jnp.where(usable, jnp.minimum(margin, curvature), 1.)
    denominator = jnp.where(usable, curvature, 1.)
    first_tail = .5*(numerator/denominator)
    binary = jnp.asarray(.5, dtype=x.dtype) ** jnp.arange(13, dtype=jnp.int32)
    tail = x[None, :] + (first_tail*binary)[:, None]*delta
    tail_scores = jax.vmap(lambda z: jnp.max(jnp.abs(residual(z)/scales)))(tail)
    candidates = jnp.concatenate((full[None, :], tail), axis=0)
    scores = jnp.concatenate((jnp.atleast_1d(norm(full_value)), tail_scores))
    return candidates, scores


def _root_gate(x, value, scales, admissible):
    finite = (jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(value))
              & jnp.all(jnp.isfinite(scales)))
    valid = (finite & jnp.all(scales > 0) & admissible(x)
             & jnp.all(jnp.abs(value) <= scales))
    return valid, finite


def _solve_with_diagnostics(residual, initial, scales, admissible, iterations,
                            early_stop, linear_solve=jnp.linalg.solve):
    """One solve, with sidecar counters; no second nonlinear solve or trace."""
    zero = jnp.array(0, dtype=jnp.int32)
    # x, correction attempts, accepted moves, damped moves, selected-index sum,
    # and terminal early-gate flag. Trial index is not a skipped-work count.
    initial_carry = (initial, zero, zero, zero, zero, jnp.array(False))

    def correction(carry, value):
        x, steps, accepted, damped, index_sum, stopped = carry
        jacobian = jax.jacfwd(residual)(x)
        delta = linear_solve(jacobian, -value)
        candidates, scores = _trial_candidates(
            residual, x, value, jacobian, delta, scales)
        feasible = jax.vmap(admissible)(candidates)
        improvement = feasible & jnp.isfinite(scores) & (scores < jnp.max(jnp.abs(value/scales)))
        x_next = candidates[jnp.argmax(improvement)]
        index = jnp.argmax(improvement).astype(jnp.int32)
        moved = jnp.any(improvement)
        result = jnp.where(jnp.any(improvement), x_next, x)
        return (result, steps+1, accepted+moved.astype(jnp.int32),
                damped+(moved & (index > 0)).astype(jnp.int32),
                index_sum+jnp.where(moved, index, zero), stopped)

    if early_stop:
        def condition(carry):
            return (carry[1] < iterations) & ~carry[-1]

        def body(carry):
            x = carry[0]
            value = residual(x)
            valid, _ = _root_gate(x, value, scales, admissible)
            return jax.lax.cond(
                valid, lambda c: (*c[:-1], jnp.array(True)),
                lambda c: correction(c, value), carry)

        final = jax.lax.while_loop(condition, body, initial_carry)
    else:
        def body(_, carry):
            return correction(carry, residual(carry[0]))
        final = jax.lax.fori_loop(0, iterations, body, initial_carry)

    x, steps, accepted, damped, index_sum, stopped = final
    # One final diagnostic residual evaluation; the independent implicit-root
    # boundary still performs its original acceptance check. No extra Newton
    # correction or candidate trial is performed for diagnostics.
    value = residual(x)
    valid, finite = _root_gate(x, value, scales, admissible)
    cast = lambda value: jnp.asarray(value, dtype=initial.dtype)
    diagnostics = {
        'newton_steps': cast(steps),
        'trial_evaluations': cast(14*steps),
        'accepted_updates': cast(accepted),
        'damped_updates': cast(damped),
        'stalled_updates': cast(steps-accepted),
        'accepted_trial_index_sum': cast(index_sum),
        'converged': cast(valid),
        'budget_exhausted': cast(~valid & (steps == iterations)),
        'early_stopped': cast(stopped),
        'status': cast(jnp.where(valid, 0, jnp.where(finite, 1, 2))),
    }
    return jnp.where(admissible(x), x, jnp.full_like(x, jnp.nan)), diagnostics


def _validate_iterations(seed, iterations):
    if seed.ndim != 1 or seed.dtype not in (jnp.dtype('float32'), jnp.dtype('float64')):
        raise TypeError('diagnostic/early-stop roots require a flat float32/float64 seed')
    precision = 24 if seed.dtype == jnp.dtype('float32') else 53
    maximum = min((2**precision)//14, (2**31-1)//14)
    if isinstance(iterations, bool) or not isinstance(iterations, Integral) or not 0 <= iterations <= maximum:
        raise ValueError('iterations must be a nonnegative static integer with exactly representable counters')


def feasible_root(residual, seed, scales, admissible, *, iterations=40,
                  has_aux=False, early_stop=False):
    """Solve a flat real-vector residual subject to an admissibility predicate.

    ``residual(x)`` and ``admissible(x)`` must be pure JAX-compatible functions.
    ``seed`` is a floating vector. ``scales`` supplies fixed positive absolute
    residual bounds, broadcastable to that vector. ``admissible`` returns one
    Boolean per solve; it is tested on every proposed point and the final root.
    The residual is evaluated even at trials later rejected as infeasible, so
    callers must allow those evaluations without Python exceptions.

    ``iterations`` is the fixed Newton-update budget (default 40), not an
    early-stopping count. Each update evaluates fourteen trial residuals. A
    zero budget only validates the seed; a seed that is already a feasible
    converged root may therefore succeed. An unconverged, nonfinite or
    infeasible final result returns NaNs through :func:`implicit_root`.

    Derivatives use the exact residual IFT at an accepted regular root, not
    derivatives of the Newton iterations, seed, scales or feasibility decisions.
    This supports forward and reverse differentiation of a regular branch; it
    does not differentiate active-set transitions or certify a singular root.
    Small residuals alone do not establish state or gradient accuracy.

    Curvature sets only a trial damping scale. The original actual finite,
    feasible, strict-merit acceptance remains decisive, including for
    nonquadratic residuals. There is no universal convergence guarantee. The
    function changes no existing solver default.

    ``has_aux=True`` returns ``(root, diagnostics)`` from the same nonlinear
    solve, with stopped floating diagnostic leaves. ``early_stop=True`` skips
    further corrections only after the full finite/admissible/residual gate
    passes. These are static options; both default to False. Counts are logical
    per-case Newton corrections and fourteen-trial evaluations, not hardware
    work. Under vmap, inactive lanes may still incur arithmetic work.

    The optional path accepts float32/float64 seeds and a nonnegative static
    iteration budget whose counters are exactly representable in that dtype.
    ``status`` is 0 for a converged feasible root, 1 for a finite gate failure,
    and 2 for nonfinite state/residual/scales. ``budget_exhausted`` is true only
    for a failed final gate at the update cap. A root accepted at the last
    update is successful. Final acceptance always uses the original IFT gate;
    an unconverged frozen iterate is never returned as a valid solution.

    Early stopping can retain a different approximate root than all fixed
    iterations. The caller must independently qualify state/gradient accuracy;
    the residual gate alone gives no such guarantee. Diagnostics are stopped,
    not differentiable iteration-count models. On failure differentiate the
    root and diagnostics projections separately; a joint invalid pullback can
    propagate NaNs through zero cotangents.
    """
    if not isinstance(has_aux, bool) or not isinstance(early_stop, bool):
        raise TypeError('has_aux and early_stop must be static booleans')
    if has_aux or early_stop:
        _validate_iterations(seed, iterations)
        def diagnosed_solve(initial):
            return _solve_with_diagnostics(residual, initial, scales, admissible,
                                           int(iterations), early_stop)
        value, diagnostics = implicit_root(
            residual, seed, diagnosed_solve, lambda x, defect: scales, has_aux=True)
        # The independent root boundary has final authority. Do not report a
        # successful precheck if its separately evaluated acceptance rejects.
        accepted = jnp.all(jnp.isfinite(value))
        diagnostics = dict(diagnostics,
            converged=accepted.astype(seed.dtype),
            budget_exhausted=((~accepted) & (diagnostics['newton_steps'] == iterations)).astype(seed.dtype),
            status=jnp.where(accepted, jnp.zeros_like(diagnostics['status']),
                             jnp.maximum(diagnostics['status'], 1.)))
        diagnostics = jax.tree_util.tree_map(jax.lax.stop_gradient, diagnostics)
        return (value, diagnostics) if has_aux else value
    def solve(initial):
        def body(_, x):
            value = residual(x)
            jacobian = jax.jacfwd(residual)(x)
            delta = jnp.linalg.solve(jacobian, -value)
            candidates, scores = _trial_candidates(
                residual, x, value, jacobian, delta, scales)
            feasible = jax.vmap(admissible)(candidates)
            improvement = feasible & jnp.isfinite(scores) & (scores < jnp.max(jnp.abs(value/scales)))
            x_next = candidates[jnp.argmax(improvement)]
            return jnp.where(jnp.any(improvement), x_next, x)
        value = jax.lax.fori_loop(0, iterations, body, initial)
        return jnp.where(admissible(value), value, jnp.full_like(value, jnp.nan))
    return implicit_root(residual, seed, solve, lambda x, defect: scales)
