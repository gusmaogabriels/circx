"""qb_ode: general JIT-compiled adaptive implicit integrator for polynomial
(quadratic / quadratic-bilinear, optionally cubic) ODE systems.

The system is expressed as tensor polynomials:

    f(x)_i = (K1 @ x)_i
             + sum_{jk} K2_ijk x_j x_k          (quadratic, K2 symmetric in j,k)
             + sum_{jkl} K3_ijkl x_j x_k x_l     (cubic, optional, K3 symmetric
                                                  in the last three indices)

with the EXACT analytic Jacobian

    J(x)_im = K1_im + 2 sum_k K2_imk x_k + 3 sum_{kl} K3_imkl x_k x_l.

Integrator
----------
Adaptive implicit Runge-Kutta with Gauss4, Radau2 or Radau3 tableaux. Each
stage solve uses simplified Newton iterations, with the Jacobian frozen at
that substep's initial state. The default fixed count does not guarantee
convergence. Implicit stage AD also supports opt-in residual-based stopping
within the same iteration cap, followed by an independent root check.

The JIT-compiled time loop is a ``lax.while_loop``. It stops at the requested
final time, the accepted-step capacity, or the accepted/rejected iteration
limit; it does not execute a padded tail of unused steps. Callers must check
``finished`` and the valid output prefix. Optional ``saveat`` sampling is
experimental; see the factory docstring for its current accuracy limitation.

Step-size controllers are selectable via ``mode``. The factory documents all
five choices; the default and the polynomial-derivative alternative are:

  * ``"doubling"`` : classic step-doubling (Richardson) error control. One full
    step vs. two half-steps; local error extrapolated with the tableau-order
    factor ``2^p - 1``. Accept/reject with a standard controller.

  * ``"analytic"`` : QB-specific analytic step selection. All higher time
    derivatives u'', u''', u'''', u^(5) are computed EXACTLY by the Lie
    recursion u^(k)(t) = F_k(u(t)), F_{k+1} = jvp(F_k, u, f(u)) — exact for any
    polynomial f. The order-4 local truncation error ~ (h^5/120)||u^(5)|| is
    used to propose a step. This controller can be stiffness-limited; it is
    not a general guarantee of accuracy or a speed advantage.

Author: built for circx (2026-07-23).
"""

import os
os.environ.setdefault("JAX_ENABLE_X64", "true")

import math
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.lax import Precision
from circx.core.solvers.implicit_root import implicit_root
from circx.core.solvers.stage_operator import StageChainOperator

jax.config.update("jax_enable_x64", True)

# ---------------------------------------------------------------------------
# Butcher tableaux for the two 2-stage implicit-RK base methods
# ---------------------------------------------------------------------------
# 2-stage Gauss-Legendre: order 4, A-stable (R(inf)=1). Best for non-stiff /
# moderately stiff and for accuracy (highest order), but RINGS on extreme
# stiff-to-equilibrium decay (Robertson) because it is not L-stable.
_C2 = 0.25 - math.sqrt(3.0) / 6.0
_C3 = 0.25 + math.sqrt(3.0) / 6.0
_A_GAUSS = np.array([[0.25, _C2], [_C3, 0.25]], dtype=np.float64)
_B_GAUSS = np.array([0.5, 0.5], dtype=np.float64)

# 2-stage Radau IIA: order 3, L-stable (R(inf)=0), stiffly accurate (last stage
# = the step, b = last row of A). Does NOT ring on deep stiff decay -> the
# method of choice for Robertson-class problems. Lower order than Gauss-4.
_A_RADAU2 = np.array([[5.0 / 12.0, -1.0 / 12.0],
                      [3.0 / 4.0, 1.0 / 4.0]], dtype=np.float64)
_B_RADAU2 = np.array([3.0 / 4.0, 1.0 / 4.0], dtype=np.float64)

# 3-stage Radau IIA: order 5, L-stable, stiffly accurate — the same method as
# Julia's RadauIIA5. Higher order -> fewer steps at a given accuracy. The stage
# solve is a 3n x 3n coupled Newton (still tiny for the systems here).
_S6 = math.sqrt(6.0)
_A_RADAU3 = np.array([
    [(88.0 - 7.0 * _S6) / 360.0, (296.0 - 169.0 * _S6) / 1800.0, (-2.0 + 3.0 * _S6) / 225.0],
    [(296.0 + 169.0 * _S6) / 1800.0, (88.0 + 7.0 * _S6) / 360.0, (-2.0 - 3.0 * _S6) / 225.0],
    [(16.0 - _S6) / 36.0, (16.0 + _S6) / 36.0, 1.0 / 9.0],
], dtype=np.float64)
_B_RADAU3 = np.array([(16.0 - _S6) / 36.0, (16.0 + _S6) / 36.0, 1.0 / 9.0],
                     dtype=np.float64)

_METHODS = {
    "gauss4": (_A_GAUSS, _B_GAUSS, 4),
    "radau2": (_A_RADAU2, _B_RADAU2, 3),
    "radau3": (_A_RADAU3, _B_RADAU3, 5),
}

# Intrinsic 3-stage Radau IIA embedded error estimator (Hairer-Wanner II.8 /
# the RADAU5 & scipy Radau estimator): an order-3 companion built from the
# stage increments Z_i = Y_i - y_n plus the (already-available) initial slope
# f(y_n), filtered by (mu_real/h I - J)^-1. The filter is L-stable, so the
# estimate stays BOUNDED on stiff transients (no ringing) and does NOT come
# from a difference of two full solves (no Newton-correlation blindness). Cost:
# ~1 stage-solve/step (vs step-doubling's 3). mu_real = real eigenvalue of
# A^-1; E is the error-weight vector on the stage increments.
_RADAU3_E = np.array([(-13.0 - 7.0 * _S6) / 3.0,
                      (-13.0 + 7.0 * _S6) / 3.0, -1.0 / 3.0], dtype=np.float64)
_RADAU3_MU_REAL = 3.0 + 3.0 ** (2.0 / 3.0) - 3.0 ** (1.0 / 3.0)
_EMBED_RADAU = {"radau3": (_RADAU3_E, _RADAU3_MU_REAL, 3)}  # (E, mu_real, est_order)

_HI = Precision.HIGHEST


def _zero_safe_rms(values):
    """RMS with a finite zero tangent on the controller's saturated branch.

    Preserve nonfinite inputs: they must still reject an invalid trial.
    """
    squared = jnp.mean(values ** 2)
    zero = squared == 0.
    return jnp.where(zero, 0., jnp.sqrt(jnp.where(zero, 1., squared)))


def _newton_until_converged(residual, initial, correction, residual_scale,
                            max_iters, *, correction_norm=None):
    """Bounded Newton loop for use *inside* an implicit root solve.

    ``correction(value, defect)`` returns the delta to subtract. Carrying the
    current defect avoids a duplicate residual evaluation in the condition.
    The count measures corrections, not residual evaluations. Nonfinite data
    or an invalid scale stops iteration; the caller must independently check
    the returned root and reject it if invalid. This helper neither certifies
    trajectory accuracy nor supplies derivatives through its dynamic loop.

    ``correction_norm(value, delta)`` optionally measures an applied update
    in solution-error units, with an acceptable bound of one. In that case,
    early termination additionally requires a small update and a contracting
    estimated remaining correction. An exact zero update is converged. The
    first nonzero update supplies the contraction baseline; it cannot alone
    establish convergence. The iteration cap and final caller guard remain.
    """
    def condition(state):
        value, defect, count, previous_norm, correction_ok = state
        scale = residual_scale(value, defect)
        finite = (jnp.all(jnp.isfinite(value))
                  & jnp.all(jnp.isfinite(defect))
                  & jnp.all(jnp.isfinite(scale))
                  & jnp.all(scale > 0))
        return ((count < max_iters) & finite
                & (jnp.any(jnp.abs(defect) > scale) | ~correction_ok))

    def iteration(state):
        value, defect, count, previous_norm, _ = state
        delta = correction(value, defect)
        updated = value - delta
        if correction_norm is None:
            norm, correction_ok = previous_norm, jnp.asarray(True)
        else:
            norm = correction_norm(updated, delta)
            has_previous = jnp.isfinite(previous_norm) & (previous_norm > 0)
            rate = norm / jnp.where(has_previous, previous_norm, 1.)
            contracting = has_previous & (rate < 1.)
            tail = rate * norm / jnp.where(contracting, 1.-rate, 1.)
            correction_ok = (jnp.isfinite(norm) & (norm >= 0.)
                             & ((norm == 0.)
                                | (contracting & (norm <= 1.) & (tail <= 1.))))
        return updated, residual(updated), count + 1, norm, correction_ok

    defect = residual(initial)
    initial_ok = (jnp.asarray(True) if correction_norm is None
                  else jnp.all(defect == 0.))
    value, _, count, _, _ = lax.while_loop(
        condition, iteration,
        (initial, defect, jnp.asarray(0, dtype=jnp.int32),
         jnp.asarray(jnp.inf, dtype=initial.dtype), initial_ok))
    return value, count


def _stage_rhs_values(f, points, mode):
    """Evaluate independent stage points, preserving the leading stage axis.

    Serial is the historical evaluation order. Vmap is an opt-in batching
    transformation, not parallel worker dispatch. Callers must qualify their
    RHS under batching, particularly conditional and custom-derivative code.
    This helper does not batch exact-Jacobian state seeds.
    """
    if mode == "serial":
        return jnp.stack([f(points[i]) for i in range(points.shape[0])])
    if mode == "vmap":
        return jax.vmap(f)(points)
    raise ValueError('stage_rhs must be "serial" or "vmap"')


def _stage_linear_solver(tableau, n, kind, layout=None, complex_mode='realified',
                         *, defer_independent=False):
    """Factor/solve I - h (A tensor J), preserving the frozen stage equations.

    ``tableau`` is a small, constant Runge--Kutta matrix. Its transformation
    does not diagonalize the physical Jacobian or discard any physical modes.
    One conjugate block suffices for a real RHS; the other is reconstructed.
    An optional physical layout uses reusable exact local-chain factors. A
    complex block defaults to a real 2n representation. ``complex_mode='native'``
    instead factors the n-dimensional complex block with the physical layout;
    both preserve all couplings and reconstruct the real stage correction.
    """
    if complex_mode not in ('realified', 'native'):
        raise ValueError("complex_mode must be 'realified' or 'native'")
    if complex_mode == 'native' and (kind != 'stage' or layout is None):
        raise ValueError("native complex_mode requires stage solving and a layout")
    A = jnp.asarray(tableau, dtype=jnp.float64)
    stages = len(tableau)
    eye = jnp.eye(n, dtype=jnp.float64)
    if kind == 'dense':
        identity = jnp.eye(stages)[:, None, :, None] * eye[None, :, None, :]
        lifted = layout.lift_stages(stages) if layout is not None else None

        def factor(J0, h):
            matrix = identity-h*(A[:, None, :, None]*J0[None, :, None, :])
            matrix = matrix.reshape(stages*n, stages*n)
            if lifted is not None:
                return lifted.factor(matrix)
            if not defer_independent:
                return jax.scipy.linalg.lu_factor(matrix)
            # Defer the columns of autonomous rows, keeping elimination
            # in the remaining columns from introducing spurious sources.
            independent = ~jnp.any((J0 != 0.) & (eye == 0.), axis=1)
            perm = jnp.argsort(jnp.tile(independent.astype(jnp.int32), stages), stable=True)
            return jax.scipy.linalg.lu_factor(matrix[:, perm]), perm

        if lifted is not None:
            return factor, lifted.solve_factored

        if not defer_independent:
            return factor, lambda factors, rhs: jax.scipy.linalg.lu_solve(factors, rhs)

        def solve(factors, rhs):
            lu, perm = factors
            out = jax.scipy.linalg.lu_solve(lu, rhs)
            return jnp.zeros_like(out).at[perm].set(out, unique_indices=True)
        return factor, solve
    if kind != 'stage':
        raise ValueError("linear_solver must be 'dense' or 'stage'")

    eigenvalues, V = np.linalg.eig(np.asarray(tableau, dtype=np.float64))
    W = np.linalg.inv(V)
    # All supported tableaux have simple eigenvalues and at most one real
    # eigenvalue. Select the real blocks and one member of each conjugate pair.
    blocks = []
    for i, value in enumerate(eigenvalues):
        if abs(value.imag) < 1e-14:
            blocks.append((float(value.real), jnp.asarray(V[:, i].real),
                           jnp.asarray(W[i].real), False))
        elif value.imag > 0:
            blocks.append((complex(value), jnp.asarray(V[:, i]),
                           jnp.asarray(W[i]), True))

    paired_layout = (layout.lift_stages(2)
                     if layout is not None and complex_mode == 'realified' else None)

    def factor(J0, h):
        if layout is None:
            return tuple(jax.scipy.linalg.lu_factor(eye-h*value*J0)
                         for value, _, _, _ in blocks)
        factors = []
        for value, _, _, paired in blocks:
            if paired and complex_mode == 'realified':
                real = eye-h*value.real*J0
                # M=real-i*h*imag(lambda)*J0, in (real,imag) coordinate order.
                cross = h*value.imag*J0
                matrix = jnp.concatenate((jnp.concatenate((real, cross), axis=1),
                                          jnp.concatenate((-cross, real), axis=1)))
                factors.append(paired_layout.factor(matrix))
            else:
                factors.append(layout.factor(eye-h*value*J0))
        return tuple(factors)

    def solve(factors, rhs):
        rhs = rhs.reshape(stages, n)
        result = jnp.zeros_like(rhs)
        for lu, (_, v, w, paired) in zip(factors, blocks):
            reduced_rhs = w@rhs
            if layout is None:
                transformed = jax.scipy.linalg.lu_solve(lu, reduced_rhs)
            elif paired and complex_mode == 'realified':
                stacked = jnp.concatenate((jnp.real(reduced_rhs), jnp.imag(reduced_rhs)))
                solved = paired_layout.solve_factored(lu, stacked)
                transformed = solved[:n]+1j*solved[n:]
            else:
                transformed = layout.solve_factored(lu, reduced_rhs)
            contribution = v[:, None]*transformed[None, :]
            result = result + (2*jnp.real(contribution) if paired else contribution)
        return result.reshape(-1)

    return factor, solve


# ---------------------------------------------------------------------------
# QB right-hand-side / Jacobian builders
# ---------------------------------------------------------------------------
def make_qb_rhs(K1, K2, K3=None):
    """Build ``(f, J)`` closures from polynomial tensors.

    Args:
        K1: [n, n] linear coefficient matrix.
        K2: [n, n, n] quadratic tensor, symmetric in the last two indices.
        K3: optional [n, n, n, n] cubic tensor, symmetric in the last three.

    Returns:
        (f, J) where f(x) -> [n] and J(x) -> [n, n] is the EXACT Jacobian.
    """
    K1 = jnp.asarray(K1, dtype=jnp.float64)
    K2 = jnp.asarray(K2, dtype=jnp.float64)
    has_k3 = K3 is not None
    if has_k3:
        K3 = jnp.asarray(K3, dtype=jnp.float64)

    def f(x):
        v = K1 @ x + jnp.einsum("ijk,j,k->i", K2, x, x, precision=_HI)
        if has_k3:
            v = v + jnp.einsum("ijkl,j,k,l->i", K3, x, x, x, precision=_HI)
        return v

    def J(x):
        m = K1 + 2.0 * jnp.einsum("imk,k->im", K2, x, precision=_HI)
        if has_k3:
            m = m + 3.0 * jnp.einsum("imkl,k,l->im", K3, x, x, precision=_HI)
        return m

    return f, J


def qb_bilinear(K2):
    """Return the symmetric bilinear form B(a, b)_i = sum_jk K2_ijk a_j b_k."""
    K2 = jnp.asarray(K2, dtype=jnp.float64)

    def B(a, b):
        return jnp.einsum("ijk,j,k->i", K2, a, b, precision=_HI)

    return B


# ---------------------------------------------------------------------------
# Core integrator factory
# ---------------------------------------------------------------------------
def _negative(values):
    # Every integrator state is binary64. Floating comparisons on some
    # accelerators treat negative subnormals as zero. Exclude both zeros.
    bits = lax.bitcast_convert_type(values, jnp.int64)
    return (bits < 0) & (bits != jnp.iinfo(jnp.int64).min)


def _crossing_allowed(rhs, start, state, width, lost_value=None):
    """Screen new negative components at their joint zero face.

    For a quasi-positive field on the nonnegative orthant, no departure
    from that orthant can pass. With signed variables, first release
    components pointing out of their face, then test the rest with the
    released values present. Each pass either stops or removes an index.
    This is a local veto, not inference of a physical domain from samples.
    """
    pending = ~_negative(start) & _negative(state)

    def probe(carry):
        mask, _ = carry
        # Only the diagnostic evaluation uses a boundary point. Never
        # substitute it for a stage, saved value, or derivative input.
        velocity = lax.stop_gradient(rhs(jnp.where(mask, 0., state)))
        # A rounded cancellation can give a spurious outward sign. Require
        # the trial to resolve the crossing: the departure must fit within
        # twice the local Euler displacement at the face. This extra veto
        # can shorten steps on genuinely signed, rapidly varying fields.
        # Compare in common power-of-two units for tiny operands. Both
        # products can otherwise flush to zero and admit a large overshoot.
        # A negative subnormal candidate needs a normal sign witness on
        # backends which flush subnormal inputs before multiplication.
        floor = jnp.finfo(state.dtype).tiny
        lift = jnp.where(jnp.abs(state) < jnp.sqrt(floor), 1. / jnp.sqrt(floor), 1.)
        departure = jnp.maximum(-state, floor) * lift
        if lost_value is not None:
            # The normal sign witness for a flushed stage only identifies
            # the face. Compare the actual departure in the lifted units.
            departure = jnp.where(_negative(lost_value), -lost_value, departure)
        resolved = 0.5 * departure <= (-velocity * lift) * width
        outward = mask & jnp.isfinite(velocity) & (velocity < 0) & resolved
        return mask & ~outward, jnp.any(outward)

    remaining, _ = lax.while_loop(
        lambda p: p[1] & jnp.any(p[0]), probe, (pending, jnp.bool_(True)))
    return ~jnp.any(remaining)


def build_integrator(f, J, n, *, method="gauss4", mode="doubling",
                     newton_iters=4, max_steps=20000, rtol=1e-6, atol=1e-9,
                     safety=0.9, min_factor=0.2, max_factor=8.0, h_min=1e-12,
                     bilinear=None, fast_mask=None, schur_vel_frac=0.02,
                     schur_ridge=1e-10, embed_cal=1.0, embed_ctrl_exp=None,
                     embed_est_order=5, embed_kI=None, embed_kP=0.08,
                     linear_solver="dense", saveat=None, step_times=None,
                     controller_ad="algorithm", stage_ad="unrolled",
                     stage_root_rtol=1e-10, stage_root_atol=1e-12,
                     stage_tangent_batch_size=None, stage_jacobian="autodiff",
                     stage_linear_solve=None, stage_linear_layout=None, newton_early_stop=False,
                     doubling_loop="unrolled", newton_linear_layout=None,
                     newton_complex_mode="realified", stage_rhs="serial",
                     trajectory_ad="forward", adjoint_tape_bytes=64 * 1024 * 1024,
                     adjoint_stage_storage="stages", newton_diagnostics=False,
                     admissible=None, stage_increment_fraction=None, time_dependent=False,
                     newton_invariant_mask=None, newton_rescue_iters=0,
                     newton_time_from_state=None, doubling_extrapolate=True):
    """Compile an adaptive implicit-RK integrator for ``u' = f(u)`` or ``f(t,u)``.

    Args:
        time_dependent: experimental opt-in for f(t,x), J(t,x)=d f/d x.
            Requires fixed implicit increment stages, Radau3 embedded control,
            forward trajectory AD and a frozen controller. All predictor,
            frozen-J, stage-residual and embedded-estimator calls use live time.
            The last Radau stage uses the live exact endpoint selected by the
            integrator; interior stages use t+c_i*h. No state coordinate is
            replaced or interpreted as a clock. The original autonomous path
            is retained when False. Discrete-VJP and other method/controller
            combinations are explicitly unsupported in this initial version.
        f: callable, f(x) -> [n], or f(t,x) with time_dependent=True.
        J: callable, physical-state Jacobian J(x) -> [n, n], or J(t,x)
            with time_dependent=True. Must be JAX-traceable.
        n: state dimension (static).
        stage_increment_fraction: optional scalar in [0, .03]. None retains
            the original slope-root path. Opt-in solves X=h*K and checks a
            state-scaled backward residual plus a final frozen-Newton correction;
            it is not a forward-error estimate. Positive values set both budgets.
            Zero uses the original slope bound in X units plus a .03 correction
            budget, so zero is not the same contract as None. Requires fixed
            implicit Radau3 embedded stages and forward trajectory AD.
        admissible: optional pure callable ``admissible(time, state) -> bool``.
            By default, require finite states and screen new negative
            components against the vector field at their zero boundary.
            This preserves the nonnegative orthant for a quasi-positive
            field with correctly evaluated face signs. Signed equations can
            still cross outwards. For other physical constraints, provide an
            explicit predicate with a frozen controller. Both paths validate
            the initial state, collocation stages, both doubling substeps,
            each proposed accepted endpoint (AFTER any
            Richardson extrapolation), and every pending requested dense sample.
            A failed check rejects the whole trial and retries with
            max(h_min, .25*h_use), within the original iteration/capacity bounds.
            No state is clipped or projected and no invalid sample enters the
            output or adjoint tape. Invalid initial input returns no valid samples,
            finished=False and NaN y_final. The predicate must return a scalar
            Boolean and use live physical inputs. It must tolerate rejected or
            nonfinite inputs under batching: vmap can evaluate inactive cond
            branches. Its decisions are numerical guards, not differentiated events.
            State/time arguments to the predicate are stopped. Callback parameter
            dependencies affect acceptance but have no smooth objective derivative
            through the Boolean decision. Stage Newton trials retain the original
            RHS domain. Checks cover converged stages, endpoints and requested
            samples, not every point between samples, conditioning or accuracy.
            Predicate costs are not Newton or RHS work counts. Sample values and
            their dense polynomial are computed once and committed only on success.
        saveat: optional fixed, finite, strictly increasing one-dimensional
            output grid, including t0 and tf. Supported with mode="doubling"
            and mode="embedded_radau". Doubling samples combine the existing
            full/two-half-step stages with continuous weights through base
            order p and match the accepted Richardson endpoint (the revised
            polynomial is recorded in FINDINGS section 43). Embedded Radau
            samples use the cubic collocation polynomial from its three stage
            slopes, with the accepted state used exactly at the endpoint.
            This cubic interpolant does not inherit the fifth-order endpoint
            accuracy. Neither mode forces steps to the output grid.
            The grid must be concrete when this factory is called. Unreached
            values are NaN with a false sample_mask; n_saved counts samples.
            For autonomous Radau3 doubling, the next-step proposal can
            limit rapid losses and, with interior output times, slower
            depletion next to a stationary fast row. This is a heuristic.
            Check reading and sensitivity convergence by refinement.
            Ordinary order conditions assume smooth solutions and converged
            stages; they do not guarantee stiff accuracy or physicality.
        step_times: optional concrete, finite, strictly increasing 1D times
            at which an accepted step must end, independently of saveat.
            Use for known corners of continuous external forcing: an output
            grid alone cannot prevent a step from skipping a narrow pulse.
            Times outside the runtime span are ignored. Empty means no extra
            boundaries. Times are fixed, not differentiable event locations;
            discontinuous state resets require a separate event treatment.
        stage_rhs: ``"serial"`` (default) keeps independent stage evaluations
              in their historical order. ``"vmap"`` batches the stage axis of
              the Newton residual and implicit residual only. Exact physical
              Jacobians retain their existing sequential stage map. Batching
              can change reduction order and conditional execution; qualify
              the supplied RHS and whole trajectory before enabling it.
        newton_invariant_mask: optional ``mask(t, u, endpoint_time)`` callback
            returning a Boolean vector of length n. The caller must establish
            that selected coordinates form an invariant zero block throughout
            this complete substep, including forcing ramps. The callback may
            disable every coordinate dynamically. Only the primal Newton
            correction matrix has the selected physical-Jacobian rows/columns
            removed; states, residuals, certificates and exact IFT Jacobians
            remain unchanged. No coordinate is clipped, reset or removed from
            differentiation. This is not a positivity guarantee. Supported
            only with the standard stage solver, implicit Radau3, frozen
            controller, forward trajectory AD, an admissible predicate, and
            either time-dependent embedded increment stages or autonomous
            doubling slope stages with unrolled substeps.
        newton_rescue_iters: static integer 0..8, default 0. After the existing
            primal Newton solve, a finite root failing the original full root
            certificate or admissible substep endpoint may receive this many
            refreshed coupled-Newton corrections. Increment rescue uses the
            full exact residual Jacobian. Autonomous slope rescue removes the
            invariant-mask rows/columns from its primal correction matrix and
            inserts identity on those diagonal coordinates. Both routes retain
            the full nonlinear residual and original final certificate; the
            increment correction certificate uses the original unmasked LU.
            No residual tolerances are relaxed. Stage IFT differentiates the
            full equations, not this iteration or its stopping decision.
            Same supported configurations as newton_invariant_mask.
        newton_time_from_state: optional ``clock(u)`` scalar callback for
            autonomous doubling Newton policies only. Normally the mask and
            rescue predicate use explicit solver/substep times. This hook
            instead uses the returned carried clock and clock+h, for an
            explicitly autonomous clock-state formulation. No coordinate or
            state dimension is assumed; RHS, controller and output times are
            unaffected. The callback does not add event/switch derivatives.
        doubling_extrapolate: default True preserves Richardson extrapolation.
            False accepts the raw second-half Radau endpoint and uses the two
            piecewise cubic collocation polynomials for requested interior
            outputs, with exact initial/midpoint/endpoint reuse. The existing
            step-doubling error estimate, divisor 31 and exponent 1/6 remain;
            the base endpoint has order five, not the extrapolated order.
            Requires autonomous Radau3 doubling, implicit stages, standard
            stage solver, frozen controller and forward trajectory AD.
            Discrete VJP is refused: its current endpoint/output transpose
            represents the extrapolated method. No positivity, dense-output
            accuracy, or trajectory sensitivity certification is implied.
        controller_ad: ``"algorithm"`` (default) differentiates the numerical
            step-size proposals on the executed branch. ``"frozen"`` stops
            derivatives of those proposals and controller memory, keeping their
            forward values unchanged. Stage, forcing, initial-state and output
            derivatives remain live. With fixed t0/tf/h0 this differentiates on
            the accepted numerical schedule; it is not the exact derivative of
            the entire adaptive algorithm. It can better approximate the ODE
            sensitivity (FINDINGS sections 48–49), but requires independent
            validation. It does not freeze physical event times, modal bases or
            active constraints, or implement derivatives for such transitions.
        trajectory_ad: ``"forward"`` (default) retains the existing solve and
            forward-sensitivity behavior. ``"discrete_vjp"`` is an opt-in
            first-order reverse rule for complete sampled trajectories, requiring
            controller_ad="frozen", stage_ad="implicit", and mode="doubling"
            or "embedded_radau", with at least two requested samples. It tapes
            accepted roots and transposes their
            exact discrete equations, including live initial-step and clipped
            final-step paths and the dense-output polynomial. It does not
            differentiate acceptance/branch changes or implement a continuous
            adjoint. Use the default path for jacfwd; forward AD through this
            custom-VJP entry point and higher reverse derivatives are unsupported.
            Primal outputs/status are unchanged. A nonzero output cotangent on
            an incomplete/invalid solve returns NaN input cotangents, even for
            a valid prefix; an explicitly zero cotangent returns zero. Mapped
            failed lanes are isolated before root derivative evaluation. This
            is not active-set, event, conditioning or accuracy certification.
        adjoint_stage_storage: ``"stages"`` (default) retains accepted roots.
            ``"recompute"`` retains accepted states/geometry and reruns only
            their original stage solves during the pullback. Replayed roots
            must pass the unchanged residual guard and reproduce accepted
            endpoints exactly. Interior samples use the versioned binary64
            absolute-term roundoff bound in ``_qb_replay_roundoff``; it allows
            equivalent reduction ordering, not arbitrary solver-tolerance drift.
            This local check is not a root-identity or gradient certificate.
            A failed check invalidates a nonzero pullback. No rejected
            trial/controller is replayed. This
            trades additional accepted-root work for less tape storage; it
            does not bound executable, output, factorization or scratch memory.
        adjoint_tape_bytes: positive integer allocation limit for discrete_vjp's
            accepted state/stage tape (default 64 MiB). Includes unused capacity
            slots and all explicit vmap case/cotangent batch axes, including
            conservative accounting for broadcast tape replicas; excludes output arrays,
            closure constants, compiler and transient linear-solve storage.
            Oversized tapes raise before execution rather than increasing a
            resource cap. No stage factors or full parameter Jacobian are taped.
        stage_ad: ``"unrolled"`` (default) differentiates the executed Newton
            iterations. ``"implicit"`` differentiates the converged coupled
            stage equations with an exact stage Jacobian, avoiding derivatives
            through the iteration matrix. A failed scaled stage residual
            produces nonfinite stages so the trial is rejected. This changes
            derivatives of under-converged solves; validate nonlinear residuals
            and trajectory sensitivities for the intended problem. It does not
            by itself add a reverse rule to the outer adaptive while-loop or handle
            changes of active constraints. Supported by all five controllers;
            the implicit-Euler companion also uses a guarded root derivative.
            Controller accuracy limitations described below still apply.
        stage_root_rtol, stage_root_atol: positive finite tolerances for the
            implicit-stage residual G=K-f(Y), scaled componentwise by
            atol+rtol*max(abs(K),abs(f(Y))). These bound a slope residual,
            not a state or gradient error. Used only with stage_ad="implicit".
        stage_tangent_batch_size: optional positive static integer limiting
            the number of exact residual-Jacobian seed vectors evaluated
            together. None retains full batching. Applies to implicit stage
            roots and the implicit-Euler companion; it changes neither the
            residual nor the derivative definition. The final dense tangent
            matrix still requires quadratic storage. Ignored by unrolled AD.
        stage_jacobian: ``"autodiff"`` (default) differentiates the full
            coupled stage residual. ``"blocks"`` assembles that same exact
            Jacobian from the physical Jacobian at each distinct stage state,
            reducing the number of AD seed directions used to construct it.
            Requires stage_ad="implicit" and no stage_tangent_batch_size.
            The physical Jacobians are differentiated directly from f; the
            frozen Newton matrix is not substituted for them. This retains
            dense stage storage unless stage_linear_layout is supplied. It is
            an opt-in assembly strategy, not a reduced model or an accuracy
            guarantee.
        stage_linear_solve: optional exact ``solve(matrix, rhs)`` backend for
            coupled stage derivatives. Requires stage_ad="implicit" and
            stage_jacobian="blocks". Defaults to dense linear algebra; does
            not change the primal Newton algorithm or physical model. The
            callback must support full coefficient derivatives and transpose
            solves. Its matrix dimension is number_of_stages * n.
        stage_linear_layout: optional ``LocalChainLayout`` partitioning the n
            physical coordinates for the exact coupled stage derivative. Requires
            stage_ad="implicit" and stage_jacobian="blocks"; excludes
            stage_linear_solve. Distinct, live physical Jacobians are still
            computed from f. Direct local/chain/border blocks avoid assembling
            the full stage matrix on the eligible scalar branch. Every physical
            coefficient remains in the differentiable matvec; an off-pattern
            entry or unsafe pivot selects the exact dense fallback without
            dropping couplings. Independent-case vmap can evaluate both branches,
            so bounded stage allocation is not promised under batching. The
            default dense representation, primal Newton solve, root guards and
            implicit-Euler companion remain unchanged. This option can help
            larger structured systems; small systems may be faster with dense
            algebra, and full trajectory/gradient accuracy still needs validation.
        newton_linear_layout: optional ``LocalChainLayout`` or ``GasSurfaceLayout``
            of the n physical coordinates for exact structured factorization
            of the frozen Newton matrices. Factors are reused across corrections and the
            embedded Radau error filter. Complex transformed stage blocks use
            a real doubled system by default. Invalid sparsity or unsafe block pivots
            select a cached full dense factorization; no coupling is dropped.
            Both linear_solver options are supported. This changes linear
            algebra, not the physical model, Newton count or exact stage
            derivative backend. The default retains the original dense LU.
        newton_complex_mode: ``"realified"`` (default) preserves the doubled
            real representation for structured complex stage blocks. ``"native"``
            factors the complex n-dimensional block directly. The latter requires
            linear_solver="stage" and a newton_linear_layout. It changes only
            the algebraic representation, not the real stage equations or the
            exact derivative backend; performance must be assessed per case.
        doubling_loop: ``"unrolled"`` (default) retains three explicit stage
            solves for step doubling. ``"scan"`` expresses those same solves
            in a compact three-iteration loop to reduce duplicated compiler
            work. Each substep retains its own factorization and the second
            half-step still evaluates its Jacobian at the first half-step's
            endpoint. Stage slopes for all three substeps remain available to
            dense output. This is a compiler strategy, not a changed method;
            compilation and execution benefits require separate measurement.
            The scan option requires mode="doubling".
        newton_early_stop: opt-in residual/correction stopping within the existing
            Newton iteration cap. Requires stage_ad="implicit". The coupled
            stages and implicit-Euler companion stop when every residual
            component satisfies the same stage_root tolerances used by their
            final independent root check, and state-scaled Newton corrections
            are small with a contracting estimated remainder. Correction
            scales stay fixed during each root solve. At the cap, the existing
            fixed-count root acceptance applies; reaching the cap is not an
            early-convergence certificate. The default fixed-iteration path is
            unchanged. Stopping earlier changes numerical polishing and may
            change the accepted mesh; check trajectory and gradient errors,
            not only residuals. It does not relax the root or step tolerances.
        newton_diagnostics: static opt-in, requiring implicit stages. Adds only
            ``newton_diagnostics`` to the result; the default result is unchanged.
            Its all/accepted/rejected arrays have rows (stage, Euler companion)
            and columns (root calls, correction sum, maximum corrections per
            root, failed roots). Counts describe the forward primal, including
            rejected trials, excluding AD and accepted-root replay. Fixed loops
            report their exact trip count; early loops report their actual
            correction count. A failed root is the existing nonfinite sentinel,
            not a new convergence decision. No extra residual/RHS evaluation,
            nonlinear solve, controller change or per-step history allocation.
            The floating counts are nondifferentiable. Differentiate diagnostics
            as a separate projection, especially on failed trajectories. The
            discrete VJP still refuses nonzero physical-output cotangents on
            incomplete solves. Counts do not establish mapped hardware work,
            convergence accuracy or performance. No PSSH inner counts are added.
        linear_solver: ``"dense"`` factors the full coupled stage matrix.
            ``"stage"`` factors smaller real/complex blocks using a constant
            tableau transformation. Both retain all stages and state variables;
            the faster choice depends on matrix size and the hardware.
        method: base implicit-RK tableau. One of

            * "gauss4" (DEFAULT): 2-stage Gauss-Legendre, order 4, A-stable
              (R(inf)=1). Highest order; best for accuracy and for non-stiff /
              moderately stiff problems. RINGS on extreme stiff-to-equilibrium
              decay (Robertson) because it is not L-stable.
            * "radau2": 2-stage Radau IIA, order 3, L-stable (R(inf)=0), stiffly
              accurate. Does NOT ring on deep stiff decay -> the method of
              choice for Robertson-class problems. Lower order than gauss4, so
              use it only where L-stability matters.
            * "radau3": 3-stage Radau IIA, order 5, L-stable, stiffly accurate
              (same method as Julia's RadauIIA5). Step-count-optimal on the stiff
              suite (order 5 -> Julia-range step counts). Stage solve is a
              3n x 3n coupled Newton.

        mode: step-size controller. One of

            * "embedded_radau": intrinsic Radau IIA embedded estimate (requires
              a radau method with a registered estimator, currently radau3).
              One stage-solve/step with a filtered order-three error estimate.
              Historical measurements on 2026-08-03 against "doubling" at
              identical nominal tolerances recorded:
              robertson 3123 steps vs 284 (11x) and 7.8 ms vs 2.9 ms; POLLU 599
              vs 77 (7.8x) and 21.5 ms vs 8.1 ms, with smaller embedded
              endpoint errors (robertson 3.66e-15 vs 2.67e-13). These observations
              do not identify a calibration defect: the order-three estimate
              and order-five step-doubling estimate control different errors.
              Compare attained full-output accuracy, sensitivities and cost
              before choosing a mode. Historical controller tuning did not
              establish a speed advantage. The default remains "doubling".

            * "doubling" (DEFAULT, best general-purpose): classic Richardson
              step-doubling (one full vs. two half steps), order-4
              extrapolation, accept/reject. Measures the METHOD error, so an
              A-stable step on a smooth (even if stiff) solution is correctly
              judged accurate and the step grows. Empirically the most efficient
              controller across the standard stiff suite (Lotka, Van der Pol,
              POLLU all at reference-competitive step counts). 3 stage solves per
              step.
            * "embedded" (L-stable companion, robust stiff detector): pairs the
              order-4 Gauss step with an implicit-Euler companion (warm-started
              from the Gauss result, 1 extra solve). Because implicit Euler is
              L-stable (R(inf)=0) while Gauss is only A-stable (R(inf)=1), the
              difference |y_Gauss - y_Euler| stays LARGE on a stiff transient the
              step would otherwise SKIP (Gauss + step-doubling both "ring" and go
              blind there). Order-1 companion -> exponent-1/2 control -> more
              CONSERVATIVE than doubling (more steps); use it when doubling's
              R(inf)=1 blindness lets a very stiff transient through. 2 solves
              per step.
            * "analytic" : QB exact-derivative control. All time derivatives up
              to u^(5) are computed EXACTLY by the Lie recursion and the order-4
              LTE ~ h^5 ||u^(5)||/120 is known in closed form (sampled at the
              two interior Gauss stage nodes + both endpoints, with a near-free
              a-posteriori gate). Near-zero rejects on NON-stiff problems
              (Lotka). WARNING: on stiff problems the exact u^(5) is
              stiffness-contaminated (~ mu^5 even on smooth solutions), so this
              controller becomes stability-limited and takes tiny steps — use
              "doubling" or "schur" for stiff systems.
            * "schur" : Schur-complement-coupled control, the step-count
              reducer for stiff-DISSIPATIVE problems. The exact Jacobian is
              partitioned fast/slow (``fast_mask``); the fast block is
              eliminated by the Schur complement ``S = J_ss - J_sf J_ff^{-1}
              J_fs``. The step is sized from the STIFFNESS-FREE slow 5th-
              derivative estimate ``S^4 @ v_slow`` (S carries only slow
              eigenvalues, so the fast-mode contamination that cripples
              "analytic" is gone), min'd with a first-order velocity limiter
              ``h_vel = frac*|x_s|/|v_s|`` that refines through fast transients
              (jumps) where the slow variables move fast. Lets the step grow to
              the slow-dynamics scale while the A-stable implicit solve keeps
              the fast block stable. Requires ``fast_mask`` (needs only f, J).

        newton_iters: fixed Newton iterations per stage solve by default
              (3-8; more for larger steps of "doubling"/"schur"). Maximum
              corrections when newton_early_stop=True. Static.
        max_steps: static capacity including the initial state; at most
              max_steps-1 steps are accepted. The total trial limit is
              8*max_steps. Without saveat this also sizes the output buffers.
              The while loop exits on completion without executing a frozen
              tail. Capacity alone does not predict the actual work.
        rtol, atol: tolerance for the step controller.
        safety, min_factor, max_factor: step-controller knobs.
        h_min: floor on the step size.
        bilinear: optional callable B(a, b) -> [n] (unused by the current schur
              controller; kept for API compatibility).
        fast_mask: length-n boolean sequence, True on FAST components. Required
              by ``mode="schur"``. Build one with ``auto_fast_mask(J, u0)``.
        schur_vel_frac: max relative slow-variable displacement per step
              (jump-resolution knob for "schur"). Smaller -> finer at jumps.
        schur_ridge: relative Tikhonov ridge on the fast block inverse (keeps
              the Schur complement finite at a nullcline crossing).
        embed_cal: multiplicative calibration on the embedded_radau error
              estimate. Default 1.0 retains the standard filtered estimate.
              Changing this factor changes the effective error tolerance; a
              speed improvement alone does not justify loosening it.
        embed_ctrl_exp: explicit step-controller exponent. Overrides the value
              derived from ``embed_est_order`` when not None.
        embed_est_order: estimator order the controller assumes. The radau3 base
              method is order 5 and its companion is order 3. The historical
              tuning default 5 (exponent 1/6) is retained for compatibility;
              it does not change the companion's order. None uses the
              registered companion order (exponent 1/4).
        embed_kI: integral gain. None uses the controller exponent.
        embed_kP: proportional gain for the PI update, folding in the
              previous accepted step's error. 0.0 recovers the plain elementary
              I-controller. This update does not include the previous step-size
              ratio used by the Hairer-Wanner / SciPy two-step predictor.

    Note:
        All five ``embed_*`` arguments affect ONLY ``mode="embedded_radau"``.
        They are inert under the default ``mode="doubling"``, so changing them
        will not alter any result produced by the standard-DAE benchmarks.

    Returns:
        solve(u0, t0, tf, h0) -> dict of jnp arrays:
            ts   [max_steps+1]      accepted step times (padded/frozen tail)
            ys   [max_steps+1, n]   accepted states
            n_saved  int            number of valid entries in ts/ys
            n_accepted, n_rejected  int step counts
            y_final                last accepted state
            sample_mask            valid prefix of ts/ys
        With saveat, ts and ys have len(saveat) rows. A grid that does not
        match the runtime t0/tf returns finished=False and no valid samples.
    """
    if newton_invariant_mask is not None and not callable(newton_invariant_mask):
        raise TypeError('newton_invariant_mask must be callable or None')
    if (isinstance(newton_rescue_iters, (bool, np.bool_))
            or not isinstance(newton_rescue_iters, (int, np.integer))
            or not 0 <= newton_rescue_iters <= 8):
        raise ValueError('newton_rescue_iters must be a static integer from 0 to 8')
    if not isinstance(doubling_extrapolate, (bool, np.bool_)):
        raise TypeError('doubling_extrapolate must be a static boolean')
    if newton_time_from_state is not None and not callable(newton_time_from_state):
        raise TypeError('newton_time_from_state must be callable or None')
    newton_policies = newton_invariant_mask is not None or newton_rescue_iters > 0
    if newton_policies or not doubling_extrapolate:
        if (method != 'radau3' or stage_ad != 'implicit'
                or controller_ad != 'frozen' or trajectory_ad != 'forward'
                or linear_solver != 'stage' or doubling_loop != 'unrolled'
                or newton_linear_layout is not None or stage_linear_layout is not None
                or stage_linear_solve is not None):
            raise ValueError('Newton policies/two-half endpoint require forward implicit Radau3, frozen controller, standard stage solver and unrolled doubling')
    if newton_policies:
        supported = ((time_dependent and mode == 'embedded_radau'
                      and stage_increment_fraction is not None and not newton_early_stop)
                     or (not time_dependent and mode == 'doubling'
                         and stage_increment_fraction is None))
        if not supported or admissible is None:
            raise ValueError('Newton policies require admissible and time-dependent embedded increments or autonomous doubling slopes')
    if newton_time_from_state is not None:
        if not newton_policies or time_dependent or mode != 'doubling':
            raise ValueError('newton_time_from_state requires autonomous doubling Newton policies')
    if not doubling_extrapolate and (mode != 'doubling' or time_dependent
                                    or stage_increment_fraction is not None):
        raise ValueError('doubling_extrapolate=False requires autonomous Radau3 doubling slopes')

    if not isinstance(time_dependent, (bool, np.bool_)):
        raise TypeError('time_dependent must be a static boolean')
    if time_dependent:
        if (method != 'radau3' or mode != 'embedded_radau'
                or stage_ad != 'implicit' or stage_increment_fraction is None
                or newton_early_stop or trajectory_ad != 'forward'
                or controller_ad != 'frozen' or doubling_loop != 'unrolled'):
            raise ValueError('time_dependent currently requires fixed implicit Radau3 increment stages, embedded/frozen/forward/unrolled')

    if stage_increment_fraction is not None:
        if stage_ad != 'implicit' or newton_early_stop:
            raise ValueError('increment prototype requires fixed implicit Newton')
        if trajectory_ad != 'forward' or mode != 'embedded_radau' or method != 'radau3':
            raise ValueError('increment prototype supports forward Radau3 embedded only')

    if admissible is not None:
        if not callable(admissible):
            raise TypeError('admissible must be callable or None')
        if controller_ad != 'frozen':
            raise ValueError('admissible requires controller_ad="frozen"')

    def state_admissible(time, state, start=None, width=None, lost_value=None):
        # This callback is a stopped numerical decision, not a physical reset.
        time, state = lax.stop_gradient(time), lax.stop_gradient(state)
        def check(_):
            if admissible is None:
                if start is None:
                    return jnp.bool_(True)
                field = (lambda x: f(time, x)) if time_dependent else f
                return _crossing_allowed(
                    field, lax.stop_gradient(start), state, lax.stop_gradient(width), lost_value)
            result = jnp.asarray(admissible(time, state))
            if result.shape != () or result.dtype != jnp.bool_:
                raise ValueError('admissible must return one scalar Boolean')
            # Some backends compare subnormals as signed zero. Require
            # the same predicate to allow a normal negative witness too.
            negative_tiny = _negative(state) & (jnp.abs(state) < jnp.finfo(state.dtype).tiny)
            return result & lax.cond(
                jnp.any(negative_tiny),
                lambda _: jnp.asarray(admissible(
                    time, jnp.where(negative_tiny, -jnp.finfo(state.dtype).tiny, state))),
                lambda _: jnp.bool_(True), operand=None)
        finite = jnp.isfinite(time) & jnp.all(jnp.isfinite(state))
        return lax.cond(finite, check, lambda _: jnp.bool_(False), operand=None)

    def stages_admissible(start, width, end, stages, base, rates, endpoint):
        # Test actual solver states, including the exact boundary clock at
        # stiffly accurate Radau nodes. Newton iterates remain trial values.
        clocks = start + width * jnp.sum(A, axis=1)
        if method.startswith("radau"):
            clocks = clocks.at[-1].set(end)
        valid = jnp.all(lax.map(lambda pair: state_admissible(*pair, base, width), (clocks, stages)))
        # A stage slope must be supported by the physical rates. Near
        # an invariant zero a coupled linear solve can introduce spurious
        # production despite a tiny absolute Newton residual. Re-evaluate
        # only when a component tries to leave zero in the positive direction.
        empty = base == 0.
        positive = jnp.any(rates > 0., axis=0)
        negative = jnp.any(rates < 0., axis=0)
        # All supported tableaux have strictly positive output weights.
        # A one-signed nonzero update from zero cannot return to zero.
        # Fail closed when an underflow loses the entire update.
        valid &= ~jnp.any(empty & (endpoint == 0.) & (positive ^ negative))
        produces = empty & positive

        def supported(_):
            actual = jax.vmap(f)(clocks, stages) if time_dependent else jax.vmap(f)(stages)
            return jnp.all(~produces | jnp.any(actual > 0., axis=0))

        valid &= lax.cond(jnp.any(produces), supported, lambda _: jnp.bool_(True), None)
        # Some devices flush small negative results to zero. Check the
        # orientation of a vanishing component in power-of-two units before
        # accepting. Never replace a state or change any physical derivative.
        tiny = jnp.finfo(stages.dtype).tiny
        suspect = (stages == 0) & (jnp.abs(base) <= jnp.sqrt(tiny))

        def sign_resolved(_):
            factor = jnp.where(jnp.any(suspect, axis=0), 1. / jnp.sqrt(tiny), 1.)
            lifted = base * factor + width * (A @ (rates * factor))
            lost = suspect & _negative(lifted)
            # A normal negative witness lets an explicit predicate ignore
            # signed components. This witness is never a returned state.
            witness = jnp.where(lost, -tiny, stages)
            return jnp.all(jnp.isfinite(lifted) | ~suspect) & lax.cond(
                jnp.any(lost),
                lambda _: jnp.all(lax.map(
                    lambda p: state_admissible(p[0], p[1], base, width, p[2]),
                    (clocks, witness, jnp.where(lost, lifted, 0.)))),
                lambda _: jnp.bool_(True), operand=None)

        return valid & lax.cond(jnp.any(suspect), sign_resolved,
                                lambda _: jnp.bool_(True), operand=None)

    if not isinstance(newton_diagnostics, (bool, np.bool_)):
        raise TypeError('newton_diagnostics must be a static boolean')
    if newton_diagnostics:
        if stage_ad != 'implicit':
            raise ValueError('newton_diagnostics requires implicit stages')
        if (isinstance(newton_iters, (bool, np.bool_))
                or not isinstance(newton_iters, (int, np.integer)) or newton_iters < 0
                or isinstance(max_steps, (bool, np.bool_))
                or not isinstance(max_steps, (int, np.integer)) or max_steps < 1
                or 24*int(max_steps)*max(int(newton_iters), 3) > 2**53
                or newton_iters > 2**31-1):
            raise ValueError('newton_diagnostics requires exactly representable bounded counts')
    if method not in _METHODS:
        raise ValueError(f"unknown method {method!r}; have {list(_METHODS)}")
    if controller_ad not in ("algorithm", "frozen"):
        raise ValueError('controller_ad must be "algorithm" or "frozen"')
    if stage_ad not in ("unrolled", "implicit"):
        raise ValueError('stage_ad must be "unrolled" or "implicit"')
    if stage_rhs not in ("serial", "vmap"):
        raise ValueError('stage_rhs must be "serial" or "vmap"')
    if doubling_loop not in ("unrolled", "scan"):
        raise ValueError('doubling_loop must be "unrolled" or "scan"')
    if doubling_loop == "scan" and mode != "doubling":
        raise ValueError('doubling_loop="scan" requires mode="doubling"')
    if not isinstance(newton_early_stop, (bool, np.bool_)):
        raise TypeError('newton_early_stop must be a static boolean')
    if newton_early_stop:
        if stage_ad != "implicit":
            raise ValueError('newton_early_stop requires stage_ad="implicit"')
        if not isinstance(newton_iters, (int, np.integer)) or newton_iters < 0:
            raise ValueError('early stopping requires nonnegative integer newton_iters')
    if stage_jacobian not in ("autodiff", "blocks"):
        raise ValueError('stage_jacobian must be "autodiff" or "blocks"')
    if stage_linear_solve is not None:
        if not callable(stage_linear_solve):
            raise TypeError('stage_linear_solve must be callable or None')
        if stage_jacobian != "blocks" or stage_ad != "implicit":
            raise ValueError('stage_linear_solve requires implicit AD and blocks Jacobian')
    if stage_linear_layout is not None:
        from circx.core.solvers.structured_linear import LocalChainLayout
        if not isinstance(stage_linear_layout, LocalChainLayout):
            raise TypeError('stage_linear_layout must be a LocalChainLayout or None')
        if stage_linear_layout.size != n:
            raise ValueError('stage_linear_layout must partition n physical coordinates')
        if stage_ad != "implicit" or stage_jacobian != "blocks":
            raise ValueError('stage_linear_layout requires implicit AD and blocks Jacobian')
        if stage_linear_solve is not None:
            raise ValueError('stage_linear_layout excludes stage_linear_solve')
    if newton_linear_layout is not None:
        from circx.core.solvers.gas_surface import GasSurfaceLayout
        from circx.core.solvers.structured_linear import LocalChainLayout
        if not isinstance(newton_linear_layout, (LocalChainLayout, GasSurfaceLayout)):
            raise TypeError('newton_linear_layout must be LocalChainLayout, GasSurfaceLayout or None')
        if newton_linear_layout.size != n:
            raise ValueError('newton_linear_layout must partition the n physical coordinates')
    if newton_complex_mode not in ('realified', 'native'):
        raise ValueError("newton_complex_mode must be 'realified' or 'native'")
    if newton_complex_mode == 'native' and (linear_solver != 'stage' or newton_linear_layout is None):
        raise ValueError('native newton_complex_mode requires stage solving and newton_linear_layout')
    if trajectory_ad not in ('forward', 'discrete_vjp'):
        raise ValueError('trajectory_ad must be "forward" or "discrete_vjp"')
    if adjoint_stage_storage not in ('stages', 'recompute'):
        raise ValueError('adjoint_stage_storage must be "stages" or "recompute"')
    if adjoint_stage_storage == 'recompute' and trajectory_ad != 'discrete_vjp':
        raise ValueError('adjoint_stage_storage="recompute" requires discrete_vjp')
    record_adjoint = trajectory_ad == 'discrete_vjp'
    if record_adjoint:
        if controller_ad != 'frozen' or stage_ad != 'implicit':
            raise ValueError('discrete_vjp requires frozen controller and implicit stages')
        if saveat is None or mode not in ('doubling', 'embedded_radau'):
            raise ValueError('discrete_vjp requires sampled doubling or embedded_radau')
        from ._qb_discrete_adjoint import validate_tape, empty_tape, make_discrete_solve
    if stage_jacobian == "blocks":
        if stage_ad != "implicit":
            raise ValueError('stage_jacobian="blocks" requires stage_ad="implicit"')
        if stage_tangent_batch_size is not None:
            raise ValueError('stage_jacobian="blocks" cannot use stage_tangent_batch_size')
    if stage_ad == "implicit":
        if not (np.isfinite(stage_root_rtol) and stage_root_rtol > 0
                and np.isfinite(stage_root_atol) and stage_root_atol > 0):
            raise ValueError('stage_root tolerances must be positive and finite')
    if mode not in ("doubling", "embedded", "embedded_radau", "analytic", "schur"):
        raise ValueError('unknown step controller mode')
    _A_bt, _b_bt, p_order = _METHODS[method]
    A = jnp.asarray(_A_bt)
    b = jnp.asarray(_b_bt)
    sampled = saveat is not None
    if step_times is not None:
        boundaries = np.asarray(step_times, dtype=np.float64)
        if (boundaries.ndim != 1 or not np.isfinite(boundaries).all()
                or not np.all(np.diff(boundaries) > 0)):
            raise ValueError('step_times must be a finite strictly increasing 1D grid')
        has_boundaries = bool(len(boundaries))
        if has_boundaries:
            step_boundaries = jnp.asarray(boundaries)
    else:
        has_boundaries = False
    if sampled:
        if mode not in ("doubling", "embedded_radau"):
            raise ValueError('saveat requires mode="doubling" or "embedded_radau"')
        grid = np.asarray(saveat, dtype=np.float64)
        if (grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all()
                or not np.all(np.diff(grid) > 0)):
            raise ValueError('saveat must be a nonempty finite strictly increasing 1D grid')
        output_times = jnp.asarray(grid)
        n_output = len(grid)
        if mode == "doubling":
            from circx.core.integration._irk_dense_output import DOUBLING_DENSE_COEFFICIENTS
            # The endpoint Richardson factor does not cancel the interior errors
            # of the lower-degree collocation polynomials. Instead, treat the
            # full/two-half stage sets as a composed RK tableau and use a continuous
            # extension satisfying ALL ordinary tree conditions through order p.
            # The degree p+1 row also matches the accepted Richardson endpoint.
            dense_coefficients = jnp.asarray(DOUBLING_DENSE_COEFFICIENTS[method])
        else:
            # Interpolate the three Radau stage slopes in normalized time, then
            # integrate their quadratic polynomial. Row j multiplies theta**(j+1):
            # V[i,j] = c[i]**j, a = V^-1 K, y(theta) = y + h sum a[j]*theta**(j+1)/(j+1).
            # These coefficients are build-time constants, independent of the
            # state/parameters. AD through the stage slopes remains live.
            nodes = np.sum(_A_bt, axis=1)
            vandermonde = np.vander(nodes, N=len(nodes), increasing=True)
            dense_coefficients = jnp.asarray(
                np.linalg.solve(vandermonde, np.eye(len(nodes)))
                / np.arange(1, len(nodes)+1)[:, None])
    eye = jnp.eye(n, dtype=jnp.float64)
    # Richardson step-doubling constants derived from the base-method order p:
    # local error ~ h^(p+1); one full vs. two half steps -> factor (2^p - 1).
    rich_denom = 2.0 ** p_order - 1.0
    ctrl_exp = 1.0 / (p_order + 1.0)
    # Total-iteration backstop for the while_loop (accepted + rejected). Generous
    # multiple of the accepted-step buffer so a healthy adaptive run never hits
    # it, but a reject-loop terminates instead of hanging.
    iter_cap = 8 * max_steps

    if mode == "embedded_radau":
        if method not in _EMBED_RADAU:
            raise ValueError(f"mode='embedded_radau' needs a Radau method with a "
                             f"registered estimator; have {list(_EMBED_RADAU)}, "
                             f"got method={method!r}.")
        _E, _mu, _eo = _EMBED_RADAU[method]
        E_vec = jnp.asarray(_E)
        mu_real = jnp.float64(_mu)
        # Retain the historical controller tuning independently of the actual
        # companion order. None selects the registered order-three estimator;
        # embed_ctrl_exp overrides either choice. No accuracy/speed equivalence
        # between these policies follows from their nominal tolerances alone.
        _eo_use = _eo if embed_est_order is None else embed_est_order
        embed_exp = (embed_ctrl_exp if embed_ctrl_exp is not None
                     else 1.0 / (_eo_use + 1.0))
        # PI gains: factor = safety*err**(-kI)*(err_prev/err)**kP.
        # kP=0 recovers the plain elementary I-controller.
        kI = jnp.float64(embed_exp if embed_kI is None else embed_kI)
        kP = jnp.float64(embed_kP)
        # --- S4 factorization-reuse vectors ------------------------------------
        # The classic filtered estimate needs  (mu_real/h I - J0)^-1 rhs, i.e. a
        # solve with the REAL block  (I - h d_real J0),  d_real = 1/mu_real being
        # the real eigenvalue of the tableau A. That real block is one diagonal
        # block of the frozen stage matrix  M = I - h (A kron J0)  under the
        # eigendecomposition A = V diag(d) V^-1. Biorthogonality of the real
        # eigenvectors gives the EXACT identity (verified to 1e-16):
        #     (I - h d_real J0)^-1 rhs = w_r^T . lu_solve(M, v_r kron rhs)
        # so the estimate is a single back-substitution against the ALREADY
        # factored M -- no second factorization. v_r / w_r precomputed here.
        _Anp = np.asarray(_A_bt, dtype=np.float64)
        _d_real = 1.0 / float(_mu)
        _wA, _VA = np.linalg.eig(_Anp)
        _ir = int(np.argmin(np.abs(_wA - _d_real)))
        v_r = jnp.asarray(np.real(_VA[:, _ir]), dtype=jnp.float64)          # (s,)
        w_r = jnp.asarray(np.real(np.linalg.inv(_VA)[_ir, :]), dtype=jnp.float64)  # (s,)
        embed_cal_c = jnp.float64(embed_cal)

    if mode == "schur":
        if fast_mask is None:
            raise ValueError("mode='schur' requires `fast_mask` "
                             "(build one with auto_fast_mask(J, u0)).")
        fmask = np.asarray(fast_mask, dtype=bool)
        s_idx = jnp.asarray(np.where(~fmask)[0], dtype=jnp.int64)
        f_idx = jnp.asarray(np.where(fmask)[0], dtype=jnp.int64)
        n_f = int(fmask.sum())
        eye_f = jnp.eye(n_f, dtype=jnp.float64)

    # -- one full implicit-RK step (general s-stage); returns the stage nodes --
    # Solves the coupled sn x sn stage system with the exact QB Jacobian by a
    # bounded Newton count. Works for any Butcher tableau (Gauss-4 s=2, Radau2
    # s=2, Radau3 s=3). Stage init K_i = f(u); Y_i = u + h Σ_j A_ij K_j;
    # residual G_i = K_i - f(Y_i); block M[i,j] = δ_ij I - h A_ij J(Y_i).
    s_stages = int(_A_bt.shape[0])
    if record_adjoint:
        if n_output < 2:
            raise ValueError('discrete_vjp requires at least two requested samples')
        tape_stages = s_stages * (3 if mode == 'doubling' else 1)
        tape_bytes = validate_tape(max_steps, n, tape_stages, adjoint_tape_bytes,
                                   storage=adjoint_stage_storage)
    predict_loss = mode == "doubling" and method == "radau3" and not time_dependent
    _factor_M, _solve_M = _stage_linear_solver(
        _A_bt, n, linear_solver, newton_linear_layout, newton_complex_mode,
        defer_independent=predict_loss)

    if not doubling_extrapolate:
        half_nodes = np.sum(_A_bt, axis=1)
        half_vander = np.vander(half_nodes, N=len(half_nodes), increasing=True)
        half_dense = jnp.asarray(np.linalg.solve(half_vander, np.eye(len(half_nodes)))
                                 / np.arange(1, len(half_nodes)+1)[:, None])

    def twohalf_dense_value(theta, u, u_h1, u_half, h, K_h1, K_h2):
        second = theta > 0.5
        local_theta = jnp.where(second, 2.*theta-1., 2.*theta)
        start = jnp.where(second, u_h1, u)
        slopes = jnp.where(second, K_h2, K_h1)
        polynomial = (0.5*h)*(half_dense@slopes)
        value = polynomial[-1]
        for k in range(polynomial.shape[0]-2, -1, -1):
            value = polynomial[k]+local_theta*value
        value = start+local_theta*value
        value = jnp.where(theta == 0., u, value)
        value = jnp.where(theta == 0.5, u_h1, value)
        return jnp.where(theta == 1., u_half, value)

    def evaluate_stage_rhs(points):
        return _stage_rhs_values(f, points, stage_rhs)

    def invariant_mask(time, state, endpoint_time):
        mask = jnp.asarray(newton_invariant_mask(time, state, endpoint_time))
        if mask.shape != (n,) or mask.dtype != jnp.bool_:
            raise ValueError('newton_invariant_mask must return a Boolean vector of length n')
        return lax.stop_gradient(mask)

    def _root_counts(count, root):
        return lax.stop_gradient(jnp.stack((jnp.float64(1.),
            jnp.asarray(count, dtype=jnp.float64), jnp.asarray(count, dtype=jnp.float64),
            (~jnp.all(jnp.isfinite(root))).astype(jnp.float64))))

    def _merge_counts(left, right):
        return (left+right).at[..., 2].set(jnp.maximum(left[..., 2], right[..., 2]))

    def _stage_newton_increment(u, h, lu, *, collect_counts=newton_diagnostics):
        # Detached opt-in prototype. X=h*K, R=X-h*f(u+A*X). The exact
        # Jacobian in X is still delta_ij I-h*A_ij*J_i. Frozen M is used
        # only for the six primal corrections and the final correction check.
        fraction = jnp.asarray(stage_increment_fraction, dtype=u.dtype)
        if fraction.shape != ():
            raise ValueError('stage_increment_fraction must be scalar')
        outer_scale = atol + rtol*jnp.abs(u)
        gain = jnp.maximum(1., jnp.maximum(jnp.max(jnp.sum(jnp.abs(A), axis=1)),
                                         jnp.sum(jnp.abs(b))))
        fraction_valid = (jnp.isfinite(fraction) & (fraction >= 0.) & (fraction <= .03))
        # Zero selects the original slope certificate expressed in X units.
        # Both routes additionally require the final frozen-Newton correction
        # to fit a state budget; zero uses .03 for this extra refusal gate.
        correction_fraction = jnp.where(fraction == 0., .03, fraction)

        def residual(flat):
            increments = flat.reshape(s_stages, n)
            points = u[None, :] + A @ increments
            return (increments-h*evaluate_stage_rhs(points)).reshape(-1)

        def residual_scale(root, defect):
            increments = root.reshape(s_stages, n)
            points = u[None, :] + A @ increments
            slopes = increments/h
            final_delta = _solve_M(lu, defect).reshape(s_stages, n)
            correction_norm = jnp.maximum(
                jnp.max(jnp.abs(A @ final_delta)/outer_scale[None, :]),
                jnp.max(jnp.abs(b @ final_delta)/outer_scale))
            finite = (fraction_valid & jnp.isfinite(h) & (h > 0.)
                      & jnp.all(jnp.isfinite(points)) & jnp.all(jnp.isfinite(slopes))
                      & jnp.all(jnp.isfinite(final_delta)) & jnp.isfinite(correction_norm)
                      & (correction_norm <= correction_fraction))
            slope_bound = h*(stage_root_atol + stage_root_rtol*jnp.maximum(
                jnp.abs(root/h), jnp.abs((root-defect)/h)))
            # |R_ic|<=fraction*scale_c/gain implies BOTH |(A R)_ic|
            # and |(b R)_c|<=fraction*scale_c by triangle inequality.
            # This bounds additive backward forcing, NOT forward root error.
            state_bound = jnp.broadcast_to(fraction*outer_scale/gain,
                                           (s_stages, n)).reshape(-1)
            bound = jnp.where(fraction == 0., slope_bound, state_bound)
            return jnp.where(finite, bound, jnp.full_like(bound, jnp.nan))

        def solve_increments(guess):
            def iteration(_, increments):
                points = u[None, :] + A @ increments
                defect = (increments-h*evaluate_stage_rhs(points)).reshape(-1)
                return increments-_solve_M(lu, defect).reshape(s_stages, n)
            value = lax.fori_loop(0, newton_iters, iteration,
                                  guess.reshape(s_stages, n)).reshape(-1)
            return ((value, jnp.asarray(newton_iters, dtype=guess.dtype))
                    if collect_counts else value)

        def exact_increment_jacobian(flat):
            points = u[None, :] + A @ flat.reshape(s_stages, n)
            jacobians = lax.map(jax.jacfwd(f), points)
            identity = jnp.eye(s_stages*n, dtype=flat.dtype).reshape(
                s_stages, n, s_stages, n)
            return (identity-h*A[:, None, :, None]*jacobians[:, :, None, :]).reshape(
                s_stages*n, s_stages*n)

        initial = (h*jnp.broadcast_to(f(u), (s_stages, n))).reshape(-1)
        if stage_linear_layout is None:
            solved = implicit_root(residual, initial, solve_increments, residual_scale,
                tangent_batch_size=stage_tangent_batch_size,
                exact_jacobian=(exact_increment_jacobian if stage_jacobian == 'blocks' else None),
                linear_solve=stage_linear_solve, has_aux=collect_counts)
        else:
            def exact_increment_operator(flat):
                points = u[None, :] + A @ flat.reshape(s_stages, n)
                jacobians = lax.map(jax.jacfwd(f), points)
                operator = StageChainOperator.create(stage_linear_layout, A, h, jacobians)
                return operator, operator.finite()
            solved = implicit_root(residual, initial, solve_increments, residual_scale,
                exact_operator=exact_increment_operator,
                linear_solve=lambda operator, rhs: operator.solve(rhs), has_aux=collect_counts)
        if collect_counts:
            flat, count = solved
        else:
            flat = solved
        increments = flat.reshape(s_stages, n)
        K = increments/h
        Y = u[None, :] + A @ increments
        u_new = u+b @ increments
        if collect_counts:
            return u_new, Y, K, _root_counts(count, K)
        return u_new, Y, K

    def _stage_newton_time_increment(t, u, h, endpoint_time, lu, *, collect_counts=newton_diagnostics, correction_lu=None):
        if correction_lu is None:
            correction_lu = lu
        # X=h*K, R_i=X_i-h*f(T_i,u+sum_j A_ij*X_j). Exact IFT:
        # R_X[i,a,j,b]=delta_ij*delta_ab-h*A_ij*f_y(T_i,Y_i)[a,b].
        # Live time/width/endpoint/forcing closure terms remain in residual.
        # Only the primal corrections use frozen J(t,u).
        nodes = jnp.sum(A, axis=1)
        times = (t+h*nodes).at[-1].set(endpoint_time)

        def evaluate_time_rhs(points):
            if stage_rhs == 'vmap':
                return jax.vmap(f)(times, points)
            return jnp.stack([f(times[i], points[i]) for i in range(s_stages)])

        def time_jacobians(points):
            return lax.map(lambda pair: jax.jacfwd(f, argnums=1)(pair[0], pair[1]),
                           (times, points))
        fraction = jnp.asarray(stage_increment_fraction, dtype=u.dtype)
        if fraction.shape != ():
            raise ValueError('stage_increment_fraction must be scalar')
        outer_scale = atol + rtol*jnp.abs(u)
        gain = jnp.maximum(1., jnp.maximum(jnp.max(jnp.sum(jnp.abs(A), axis=1)),
                                         jnp.sum(jnp.abs(b))))
        fraction_valid = (jnp.isfinite(fraction) & (fraction >= 0.) & (fraction <= .03))
        # Zero selects the original slope certificate expressed in X units.
        # Both routes additionally require the final frozen-Newton correction
        # to fit a state budget; zero uses .03 for this extra refusal gate.
        correction_fraction = jnp.where(fraction == 0., .03, fraction)

        def residual(flat):
            increments = flat.reshape(s_stages, n)
            points = u[None, :] + A @ increments
            return (increments-h*evaluate_time_rhs(points)).reshape(-1)

        def residual_scale(root, defect):
            increments = root.reshape(s_stages, n)
            points = u[None, :] + A @ increments
            slopes = increments/h
            final_delta = _solve_M(lu, defect).reshape(s_stages, n)
            correction_norm = jnp.maximum(
                jnp.max(jnp.abs(A @ final_delta)/outer_scale[None, :]),
                jnp.max(jnp.abs(b @ final_delta)/outer_scale))
            finite = (fraction_valid & jnp.isfinite(h) & (h > 0.)
                      & jnp.all(jnp.isfinite(points)) & jnp.all(jnp.isfinite(slopes))
                      & jnp.all(jnp.isfinite(final_delta)) & jnp.isfinite(correction_norm)
                      & (correction_norm <= correction_fraction))
            slope_bound = h*(stage_root_atol + stage_root_rtol*jnp.maximum(
                jnp.abs(root/h), jnp.abs((root-defect)/h)))
            # |R_ic|<=fraction*scale_c/gain implies BOTH |(A R)_ic|
            # and |(b R)_c|<=fraction*scale_c by triangle inequality.
            # This bounds additive backward forcing, NOT forward root error.
            state_bound = jnp.broadcast_to(fraction*outer_scale/gain,
                                           (s_stages, n)).reshape(-1)
            bound = jnp.where(fraction == 0., slope_bound, state_bound)
            return jnp.where(finite, bound, jnp.full_like(bound, jnp.nan))

        def solve_increments(guess):
            def iteration(_, increments):
                points = u[None, :] + A @ increments
                defect = (increments-h*evaluate_time_rhs(points)).reshape(-1)
                return increments-_solve_M(correction_lu, defect).reshape(s_stages, n)
            value = lax.fori_loop(0, newton_iters, iteration,
                                  guess.reshape(s_stages, n)).reshape(-1)
            if newton_rescue_iters:
                def root_and_endpoint_ok(root):
                    defect = residual(root)
                    scale = residual_scale(root, defect)
                    valid = (jnp.all(jnp.isfinite(root)) & jnp.all(jnp.isfinite(defect))
                             & jnp.all(jnp.isfinite(scale)) & jnp.all(scale > 0)
                             & jnp.all(jnp.abs(defect) <= scale))
                    return valid & state_admissible(endpoint_time, u+b@root.reshape(s_stages, n))

                def needs_rescue(pair):
                    root, count = pair
                    return ((count < newton_rescue_iters) & jnp.all(jnp.isfinite(root))
                            & ~root_and_endpoint_ok(root))

                def refreshed_newton(pair):
                    root, count = pair
                    defect = residual(root)
                    matrix = exact_increment_jacobian(root)
                    correction = jnp.linalg.solve(matrix, defect)
                    return root-correction, count+jnp.int64(1)

                value, corrections = lax.while_loop(
                    needs_rescue, refreshed_newton, (value, jnp.int64(0)))
                return ((value, jnp.asarray(newton_iters+corrections, dtype=guess.dtype))
                        if collect_counts else value)
            return ((value, jnp.asarray(newton_iters, dtype=guess.dtype))
                    if collect_counts else value)

        def exact_increment_jacobian(flat):
            points = u[None, :] + A @ flat.reshape(s_stages, n)
            jacobians = time_jacobians(points)
            identity = jnp.eye(s_stages*n, dtype=flat.dtype).reshape(
                s_stages, n, s_stages, n)
            return (identity-h*A[:, None, :, None]*jacobians[:, :, None, :]).reshape(
                s_stages*n, s_stages*n)

        initial = (h*jnp.broadcast_to(f(t, u), (s_stages, n))).reshape(-1)
        if stage_linear_layout is None:
            solved = implicit_root(residual, initial, solve_increments, residual_scale,
                tangent_batch_size=stage_tangent_batch_size,
                exact_jacobian=(exact_increment_jacobian if stage_jacobian == 'blocks' else None),
                linear_solve=stage_linear_solve, has_aux=collect_counts)
        else:
            def exact_increment_operator(flat):
                points = u[None, :] + A @ flat.reshape(s_stages, n)
                jacobians = time_jacobians(points)
                operator = StageChainOperator.create(stage_linear_layout, A, h, jacobians)
                return operator, operator.finite()
            solved = implicit_root(residual, initial, solve_increments, residual_scale,
                exact_operator=exact_increment_operator,
                linear_solve=lambda operator, rhs: operator.solve(rhs), has_aux=collect_counts)
        if collect_counts:
            flat, count = solved
        else:
            flat = solved
        increments = flat.reshape(s_stages, n)
        K = increments/h
        Y = u[None, :] + A @ increments
        u_new = u+b @ increments
        if collect_counts:
            return u_new, Y, K, _root_counts(count, K)
        return u_new, Y, K

    def rk_step_stages_time(t, u, h, endpoint_time=None, *, collect_counts=newton_diagnostics):
        # This callable is also the direct one-step control surface. A standalone
        # step uses t+h; the adaptive caller passes its exact clipped endpoint.
        if endpoint_time is None:
            endpoint_time = t+h
        J0 = J(t, u)
        lu = _factor_M(J0, h)
        correction_lu = lu
        if newton_invariant_mask is not None:
            zero_mask = invariant_mask(t, u, endpoint_time)
            restricted_J = jnp.where(zero_mask[:, None] | zero_mask[None, :], 0., J0)
            correction_lu = lax.cond(jnp.any(zero_mask),
                lambda _: _factor_M(restricted_J, h), lambda _: lu, operand=None)
        if collect_counts:
            u_new, Y, K, counts = _stage_newton_time_increment(
                t, u, h, endpoint_time, lu, collect_counts=True, correction_lu=correction_lu)
            return u_new, Y, K, lu, J0, counts
        u_new, Y, K = _stage_newton_time_increment(
            t, u, h, endpoint_time, lu, collect_counts=False, correction_lu=correction_lu)
        return u_new, Y, K, lu, J0

    def _stage_newton(u, h, lu, *, collect_counts=newton_diagnostics,
                      stage_time=None, stage_endpoint_time=None):
        if stage_increment_fraction is not None:
            return _stage_newton_increment(u, h, lu, collect_counts=collect_counts)
        correction_lu = lu
        if newton_policies:
            if stage_time is None or stage_endpoint_time is None:
                raise ValueError('Newton policies require explicit autonomous substep times')
            policy_time, policy_endpoint = stage_time, stage_endpoint_time
            if newton_time_from_state is not None:
                policy_time = jnp.asarray(newton_time_from_state(u), dtype=u.dtype)
                if policy_time.shape != ():
                    raise ValueError('newton_time_from_state must return one scalar')
                policy_endpoint = policy_time+h
            zero_mask = (jnp.zeros(n, dtype=bool) if newton_invariant_mask is None
                         else invariant_mask(policy_time, u, policy_endpoint))
            if newton_invariant_mask is not None:
                def restricted_factor(_):
                    original_J = J(u)
                    correction_J = jnp.where(zero_mask[:, None] | zero_mask[None, :], 0., original_J)
                    return _factor_M(correction_J, h)
                correction_lu = lax.cond(jnp.any(zero_mask), restricted_factor,
                                         lambda _: lu, operand=None)
        # SIMPLIFIED Newton (RADAU5 / Hairer-Wanner IV.8) against an ALREADY
        # factored frozen-J iteration matrix `lu`: every iteration is a cheap
        # back-substitution (no re-factorization, no re-evaluated Jacobian).
        # Linear (not quadratic) convergence -- fine because the exact QB slope
        # warm-start f(u) is already close and the controller keeps h small
        # where J varies. A frozen-J divergence (stiff corner, e.g. van der Pol
        # nullcline) yields a non-finite u_new that the `bad` guard rejects ->
        # shrink h -> retry at an h small enough for the frozen J to converge.
        def iterate(initial):
            def iteration(_, K):
                Y = u[None, :] + h * (A @ K)
                fY = evaluate_stage_rhs(Y)
                G = (K - fY).reshape(-1)
                return K - _solve_M(correction_lu, G).reshape(s_stages, n)
            # Static trip count retains forward/reverse AD through the
            # iterations without duplicating their body in the traced graph.
            return jax.lax.fori_loop(0, newton_iters, iteration, initial)

        initial = jnp.broadcast_to(f(u), (s_stages, n))
        if stage_ad == "unrolled":
            K = iterate(initial)
        else:
            def residual(flat):
                stages = flat.reshape(s_stages, n)
                points = u[None, :] + h * (A @ stages)
                values = evaluate_stage_rhs(points)
                return (stages-values).reshape(-1)

            def residual_scale(root, defect):
                rhs = root-defect
                return stage_root_atol + stage_root_rtol*jnp.maximum(
                    jnp.abs(root), jnp.abs(rhs))

            def exact_stage_jacobian(flat):
                stages = flat.reshape(s_stages, n)
                points = u[None, :] + h * (A @ stages)
                # dG[i,a]/dK[j,b] = delta[i,j]*delta[a,b]
                #                    - h*A[i,j]*f_y(Y[i])[a,b].
                # Keep each stage's physical Jacobian distinct. Differentiating
                # f directly also preserves the parameter and clock paths.
                jacobians = jax.lax.map(jax.jacfwd(f), points)
                identity = jnp.eye(s_stages*n, dtype=flat.dtype).reshape(
                    s_stages, n, s_stages, n)
                blocks = (identity - h*A[:, None, :, None]
                          * jacobians[:, :, None, :])
                return blocks.reshape(s_stages*n, s_stages*n)

            def solve_stages(guess):
                if newton_early_stop:
                    def correction_norm(root, delta):
                        changes = delta.reshape(s_stages, n)
                        # G=K-f(Y) is in slope units. A small G alone can
                        # prematurely accept the explicit predictor at large h.
                        # Measure applied Newton updates in state units, at
                        # both the stages and endpoint, reserving 3% of the
                        # outer error scale for the nonlinear solve. This is
                        # an early-exit criterion, not a solution-error proof.
                        # A fixed scale makes consecutive correction norms
                        # comparable for the contraction estimate.
                        scale = .03 * (atol + rtol * jnp.abs(u))
                        return jnp.maximum(
                            jnp.max(jnp.abs(h * (A @ changes)) / scale[None, :]),
                            jnp.max(jnp.abs(h * (b @ changes)) / scale))

                    if collect_counts:
                        root, count = _newton_until_converged(
                            residual, guess, lambda _, defect: _solve_M(correction_lu, defect),
                            residual_scale, newton_iters,
                            correction_norm=correction_norm)
                        return root, count.astype(guess.dtype)
                    return _newton_until_converged(
                        residual, guess, lambda _, defect: _solve_M(correction_lu, defect),
                        residual_scale, newton_iters,
                        correction_norm=correction_norm)[0]
                if collect_counts:
                    return (iterate(guess.reshape(s_stages, n)).reshape(-1),
                            jnp.asarray(newton_iters, dtype=guess.dtype))
                return iterate(guess.reshape(s_stages, n)).reshape(-1)

            if newton_rescue_iters:
                base_solve_stages = solve_stages

                def solve_stages(guess):
                    solved = base_solve_stages(guess)
                    value = solved[0] if collect_counts else solved
                    count = (solved[1] if collect_counts
                             else jnp.asarray(newton_iters, dtype=guess.dtype))

                    def root_and_endpoint_ok(root):
                        defect = residual(root)
                        scale = residual_scale(root, defect)
                        valid = (jnp.all(jnp.isfinite(root)) & jnp.all(jnp.isfinite(defect))
                                 & jnp.all(jnp.isfinite(scale)) & jnp.all(scale > 0)
                                 & jnp.all(jnp.abs(defect) <= scale))
                        return valid & state_admissible(policy_endpoint, u+h*(b@root.reshape(s_stages, n)))

                    stage_mask = jnp.tile(zero_mask, s_stages)

                    def needs_rescue(pair):
                        root, extra = pair
                        return ((extra < newton_rescue_iters) & jnp.all(jnp.isfinite(root))
                                & ~root_and_endpoint_ok(root))

                    def refreshed_newton(pair):
                        root, extra = pair
                        defect = residual(root)
                        original_matrix = exact_stage_jacobian(root)
                        matrix = (jnp.where(stage_mask[:, None] | stage_mask[None, :], 0., original_matrix)
                                  + jnp.diag(stage_mask.astype(root.dtype)))
                        delta = jnp.linalg.solve(matrix, defect)
                        return root-delta, extra+jnp.int64(1)

                    value, extra = lax.while_loop(
                        needs_rescue, refreshed_newton, (value, jnp.int64(0)))
                    return (value, count+extra.astype(guess.dtype)) if collect_counts else value

            if stage_linear_layout is None:
                if collect_counts:
                    root, count = implicit_root(residual, initial.reshape(-1),
                        solve_stages, residual_scale,
                        tangent_batch_size=stage_tangent_batch_size,
                        exact_jacobian=(exact_stage_jacobian
                                        if stage_jacobian == "blocks" else None),
                        linear_solve=stage_linear_solve, has_aux=True)
                    K = root.reshape(s_stages, n)
                else:
                    K = implicit_root(residual, initial.reshape(-1),
                                      solve_stages,
                                      residual_scale,
                                      tangent_batch_size=stage_tangent_batch_size,
                                      exact_jacobian=(exact_stage_jacobian
                                                      if stage_jacobian == "blocks"
                                                      else None),
                                      linear_solve=stage_linear_solve).reshape(s_stages, n)
            else:
                def exact_stage_operator(flat):
                    stages = flat.reshape(s_stages, n)
                    points = u[None, :] + h * (A @ stages)
                    jacobians = jax.lax.map(jax.jacfwd(f), points)
                    operator = StageChainOperator.create(stage_linear_layout, A, h, jacobians)
                    return operator, operator.finite()
                if collect_counts:
                    root, count = implicit_root(residual, initial.reshape(-1), solve_stages,
                        residual_scale, exact_operator=exact_stage_operator,
                        linear_solve=lambda operator, rhs: operator.solve(rhs), has_aux=True)
                    K = root.reshape(s_stages, n)
                else:
                    K = implicit_root(residual, initial.reshape(-1), solve_stages,
                        residual_scale, exact_operator=exact_stage_operator,
                        linear_solve=lambda operator, rhs: operator.solve(rhs)).reshape(s_stages, n)
        Y = u[None, :] + h * (A @ K)                         # final stage nodes
        u_new = u + h * (b @ K)                              # Σ_i b_i K_i
        if collect_counts:
            return u_new, Y, K, _root_counts(count, K)
        return u_new, Y, K                                   # Y,K: (s, n)

    def rk_step_stages(u, h, *, collect_counts=newton_diagnostics):
        # One full implicit-RK step: freeze J0 = J(u), factor M(h, J0) ONCE,
        # then simplified-Newton on it. Hands back the frozen LU factor and J0 so
        # the embedded_radau error estimate can reuse THIS factorization (a
        # back-substitution) instead of forming and factoring a second matrix
        # (mu_real/h I - J) every step.
        J0 = J(u)                                            # frozen once
        lu = _factor_M(J0, h)                                # factor ONCE
        if collect_counts:
            u_new, Y, K, counts = _stage_newton(u, h, lu, collect_counts=True)
            return u_new, Y, K, lu, J0, counts
        u_new, Y, K = _stage_newton(u, h, lu, collect_counts=False)
        return u_new, Y, K, lu, J0                           # Y,K: (s, n)

    def rk_step(u, h):
        return rk_step_stages(u, h)[0]

    # -- embedded stiff error estimate: L-stable implicit-Euler companion ---
    # The base method's error estimate can go blind on a stiff transient when the
    # method is A- but not L-stable (Gauss, R(inf)=1): it (and Richardson
    # step-doubling, and any estimate from its own stages) RINGS to the manifold,
    # so a huge step that SKIPS the transient is wrongly accepted. The fix is a
    # companion with DIFFERENT stiff damping: implicit Euler is L-stable
    # (R(inf)=0) and DAMPS the transient, so |y_base - y_Euler| stays LARGE where
    # the base estimate is blind and vanishes on the smooth slow manifold. The
    # Euler solve warm-starts from the base result (already close) so 2-3 Newton
    # iters converge it. Order-1 companion -> estimate ~ O(h^2) -> exponent-1/2.
    def embedded_error(u, u_new, h):
        def iterate(y):
            def iteration(_, y):
                F = y - u - h * f(y)
                M = eye - h * J(y)
                return y - jnp.linalg.solve(M, F)
            return jax.lax.fori_loop(0, max(newton_iters, 3), iteration, y)
        if stage_ad == "implicit":
            def residual(y):
                return y-u-h*f(y)

            def residual_scale(y, defect):
                return stage_root_atol + stage_root_rtol*jnp.maximum(
                    jnp.abs(y), jnp.abs(y-defect))

            def solve_companion(guess):
                if newton_early_stop:
                    def correction_norm(y, delta):
                        scale = .03 * (atol + rtol * jnp.abs(u))
                        return jnp.max(jnp.abs(delta) / scale)

                    if newton_diagnostics:
                        root, count = _newton_until_converged(
                            residual, guess,
                            lambda y, defect: jnp.linalg.solve(eye-h*J(y), defect),
                            residual_scale, max(newton_iters, 3),
                            correction_norm=correction_norm)
                        return root, count.astype(guess.dtype)
                    return _newton_until_converged(
                        residual, guess,
                        lambda y, defect: jnp.linalg.solve(eye-h*J(y), defect),
                        residual_scale, max(newton_iters, 3),
                        correction_norm=correction_norm)[0]
                if newton_diagnostics:
                    return iterate(guess), jnp.asarray(max(newton_iters, 3), dtype=guess.dtype)
                return iterate(guess)

            if newton_diagnostics:
                y, count = implicit_root(residual, u_new, solve_companion, residual_scale,
                    tangent_batch_size=stage_tangent_batch_size,
                    exact_jacobian=((lambda y: eye-h*jax.jacfwd(f)(y))
                                    if stage_jacobian == "blocks" else None), has_aux=True)
            else:
                y = implicit_root(residual, u_new, solve_companion, residual_scale,
                    tangent_batch_size=stage_tangent_batch_size,
                    exact_jacobian=((lambda y: eye-h*jax.jacfwd(f)(y))
                                    if stage_jacobian == "blocks" else None))
        else:
            y = iterate(u_new)
        E = u_new - y
        scale = atol + rtol * jnp.maximum(jnp.abs(u), jnp.abs(u_new))
        if newton_diagnostics:
            return _zero_safe_rms(E / scale), _root_counts(count, y)
        return _zero_safe_rms(E / scale)

    # -- exact higher time-derivatives via the Lie recursion ---------------
    # u^(k)(t) = F_k(u(t)),  F_1 = f,  F_{k+1}(x) = jvp(F_k, x, f(x)).
    def F2(x):
        _, d = jax.jvp(f, (x,), (f(x),))
        return d

    def F3(x):
        _, d = jax.jvp(F2, (x,), (f(x),))
        return d

    def F4(x):
        _, d = jax.jvp(F3, (x,), (f(x),))
        return d

    def F5(x):
        _, d = jax.jvp(F4, (x,), (f(x),))
        return d

    def lte5_density(x):
        # scaled order-5 LTE density: realized order-4 LTE ~ h^5 * density.
        u5 = F5(x)
        scale = atol + rtol * jnp.abs(x)
        return _zero_safe_rms(u5 / scale) / 120.0

    # -- Schur-reduced (slow-subspace) step proposal -----------------------
    # Returns the proposed step h at state x, sized by the STIFFNESS-FREE slow
    # dynamics: the fast block is Schur-eliminated, so S carries only the slow
    # eigenvalues and S^4 @ v_slow is a clean slow 5th-derivative estimate for
    # the order-4 method. A first-order velocity limiter refines through the
    # fast transients (jumps) where the slow variables themselves move fast.
    def schur_hprop(x, cap):
        Jm = J(x)
        Jss = Jm[jnp.ix_(s_idx, s_idx)]
        Jsf = Jm[jnp.ix_(s_idx, f_idx)]
        Jfs = Jm[jnp.ix_(f_idx, s_idx)]
        Jff = Jm[jnp.ix_(f_idx, f_idx)]
        # Tikhonov-regularized fast-block solve: finite at a nullcline crossing
        # (Jff -> singular), where the velocity limiter takes over.
        ridge = schur_ridge * (_zero_safe_rms(Jff) * math.sqrt(Jff.size) + 1.0)
        Jff_reg = Jff.T @ Jff + (ridge ** 2) * eye_f
        Jff_inv = jnp.linalg.solve(Jff_reg, Jff.T)      # ~ Jff^{-1}
        S = Jss - Jsf @ (Jff_inv @ Jfs)                 # slow effective Jac
        v = f(x)
        vs = v[s_idx]
        scale = atol + rtol * jnp.abs(x[s_idx])
        # slow 5th-derivative estimate ~ S^4 v_s  (linear reduced model)
        d = vs
        for _ in range(4):
            d = S @ d
        dens = _zero_safe_rms(d / scale) / 120.0
        # Above cap this ceiling cannot restrict the embedded proposal.
        # Bound inverse-power inputs before AD, avoiding 0*inf at equilibrium.
        h_lte = safety * jnp.maximum(dens, (safety / cap) ** 5) ** (-0.2)
        # first-order slow-displacement limiter (catches jumps)
        vel = jnp.max(jnp.abs(vs) / (jnp.abs(x[s_idx]) + atol))
        h_vel = schur_vel_frac / jnp.maximum(vel, schur_vel_frac / cap)
        return jnp.minimum(h_lte, h_vel)

    def _do_step(carry):
        if record_adjoint:
            carry, tape = carry
        if newton_diagnostics:
            carry, totals = carry[:-1], carry[-1]
            trial_stage = jnp.zeros(4, dtype=jnp.float64)
            trial_companion = jnp.zeros(4, dtype=jnp.float64)
        (t, u, h, n_saved, n_acc, n_rej, finished, ts_buf, ys_buf, tf,
         err_prev) = carry
        if record_adjoint:
            saved_before, accepted_before = n_saved, n_acc
            first_trial = (n_acc + n_rej) == 0
        err_prev_new = err_prev   # default; the embedded_radau branch updates it

        # Known forcing corners must be resolved even when local error probes
        # see zero on both sides of a narrow pulse. The boundary remainder may
        # be shorter than the ordinary step floor. Exact landing prevents a
        # roundoff-sized duplicate boundary step on the next iteration.
        step_end = tf
        if has_boundaries:
            boundary_index = jnp.searchsorted(step_boundaries, t, side="right")
            next_boundary = step_boundaries[jnp.minimum(boundary_index, len(boundaries)-1)]
            step_end = jnp.minimum(tf, jnp.where(boundary_index < len(boundaries),
                                                next_boundary, tf))
        h_use = jnp.minimum(jnp.maximum(h, h_min), step_end - t)

        if mode == "embedded_radau":
            # Historical same-tolerance comparisons used more steps than
            # doubling, but attained different endpoint accuracy. They do not
            # establish a scaling defect in this standard filtered estimate.
            # Full-output work-precision and sensitivity checks remain necessary.
            #
            # S4 -- REUSE-THE-FACTORIZATION embedded estimate. Intrinsic Radau IIA
            # error  err = (mu_real/h I - J)^-1 (f(u) + E.Z/h),  L-stable filtered
            # so it stays bounded on stiff transients (no ringing, no
            # two-full-solve correlation blindness). The filter solve is done by a
            # single back-substitution against the frozen stage LU `lu` (see
            # build-time note) instead of a SECOND factorization of
            # (mu_real/h I - J) -- net cost ~1 factorization/step + back-subs.
            if time_dependent:
                endpoint_time = jnp.where(h_use == step_end-t, step_end, t+h_use)
                if newton_diagnostics:
                    u_full, Yst, Kst, lu, J0, trial_stage = rk_step_stages_time(t, u, h_use, endpoint_time)
                else:
                    u_full, Yst, Kst, lu, J0 = rk_step_stages_time(t, u, h_use, endpoint_time)
            else:
                if newton_diagnostics:
                    u_full, Yst, Kst, lu, J0, trial_stage = rk_step_stages(u, h_use)
                else:
                    u_full, Yst, Kst, lu, J0 = rk_step_stages(u, h_use)
            bad = jnp.any(~jnp.isfinite(u_full))
            Z = h_use * (A @ Kst)                     # stage increments (s, n)
            rhs = (f(t, u) if time_dependent else f(u)) + (E_vec @ Z) / h_use
            # (I - h d_real J0)^-1 rhs via the reused factor: w_r^T M^-1(v_r kron rhs)
            Rbig = (v_r[:, None] * rhs[None, :]).reshape(-1)          # (s*n,)
            W = _solve_M(lu, Rbig).reshape(s_stages, n)
            filt = w_r @ W                                            # (n,)
            ev = embed_cal_c * (h_use / mu_real) * filt              # (mu_real/h I-J)^-1 rhs
            scale = atol + rtol * jnp.maximum(jnp.abs(u), jnp.abs(u_full))
            err = jnp.maximum(_zero_safe_rms(ev / scale), 1e-300)
            accept = ((err <= 1.0) & (~bad)) | finished
            # PI step update. kP=0 recovers the plain I-controller; the second
            # term uses the previous accepted error, not a previous step-size
            # ratio. Keep the historical policy unchanged by output sampling.
            log_factor = (jnp.log(safety) - (kI + kP) * jnp.log(err)
                          + kP * jnp.log(jnp.maximum(err_prev, 1e-300)))
            factor = jnp.exp(jnp.clip(log_factor, jnp.log(min_factor),
                                     jnp.log(max_factor)))
            factor = jnp.where(bad, 0.25, factor)
            h_next = jnp.clip(h_use * factor, h_min, jnp.inf)
            # remember this step's error for the predictive term (accepted&real only)
            err_prev_new = jnp.where(accept & (~finished), err, err_prev)
        elif mode == "embedded":
            if newton_diagnostics:
                u_full, Yst, Kst, _lu, _J0, trial_stage = rk_step_stages(u, h_use)
            else:
                u_full, Yst, Kst, _lu, _J0 = rk_step_stages(u, h_use)
            bad = jnp.any(~jnp.isfinite(u_full))
            if newton_diagnostics:
                error, trial_companion = embedded_error(u, u_full, h_use)
                err = jnp.maximum(error, 1e-300)
            else:
                err = jnp.maximum(embedded_error(u, u_full, h_use), 1e-300)
            accept = ((err <= 1.0) & (~bad)) | finished
            # order-1 companion error ~ O(h^2) -> exponent 1/2 controller
            factor = jnp.clip(safety * jnp.maximum(err, (safety/max_factor)**2) ** (-0.5),
                              min_factor, max_factor)
            factor = jnp.where(bad, 0.25, factor)
            h_next = jnp.clip(h_use * factor, h_min, jnp.inf)
        elif mode == "analytic":
            if newton_diagnostics:
                u_full, Yst, Kst, _lu, _J0, trial_stage = rk_step_stages(u, h_use)
            else:
                u_full, Yst, Kst, _lu, _J0 = rk_step_stages(u, h_use)
            bad = jnp.any(~jnp.isfinite(u_full))
            # sample the exact order-5 LTE density at interior stage nodes and
            # both endpoints -> catches sharp features the endpoint alone misses
            dens = jnp.max(jnp.stack(
                [lte5_density(u), lte5_density(u_full)]
                + [lte5_density(Yst[i]) for i in range(s_stages)]))
            err_real = (h_use ** 5) * dens        # realized order-4 LTE (scaled)
            accept = ((err_real <= 1.0) & (~bad)) | finished
            h_ideal = safety * jnp.maximum(dens, (safety/(h_use*max_factor))**5) ** (-0.2)
            h_next = jnp.clip(h_ideal, h_min, h_use * max_factor)
            h_next = jnp.where(bad, h_use * 0.25, h_next)
        elif mode == "schur":
            if newton_diagnostics:
                u_full, Yst, Kst, _lu, _J0, trial_stage = rk_step_stages(u, h_use)
            else:
                u_full, Yst, Kst, _lu, _J0 = rk_step_stages(u, h_use)
            bad = jnp.any(~jnp.isfinite(u_full))
            # ROBUST schur: the embedded METHOD error gates acceptance (it stays
            # large on a stiff transient / abrupt jump, so a step that skips one
            # is rejected), while the Schur-reduced slow proposal is the CEILING
            # on the next step -> big steps on the slow manifold, safe at jumps.
            if newton_diagnostics:
                error, trial_companion = embedded_error(u, u_full, h_use)
                err = jnp.maximum(error, 1e-300)
            else:
                err = jnp.maximum(embedded_error(u, u_full, h_use), 1e-300)
            accept = ((err <= 1.0) & (~bad)) | finished
            h_ceiling = jnp.min(jnp.stack(
                [schur_hprop(u_full, h_use * max_factor)]
                + [schur_hprop(Yst[i], h_use * max_factor) for i in range(s_stages)]))
            factor = jnp.clip(safety * jnp.maximum(err, (safety/max_factor)**2) ** (-0.5),
                              min_factor, max_factor)
            h_embed = h_use * factor
            h_next = jnp.where(accept, jnp.minimum(h_embed, h_ceiling), h_embed)
            h_next = jnp.clip(h_next, h_min, jnp.inf)
            h_next = jnp.where(bad, h_use * 0.25, h_next)
        else:  # "doubling": step-doubling Richardson control
            # Step-doubling Richardson control. Each sub-step freezes its own
            # Jacobian: J(u) for the full step and the first half, J(u_h1) for
            # the second half.
            #
            # DO NOT share one M(h/2, J(u)) across both half-steps to save a
            # factorization (tried 2026-08-03, reverted). The tempting argument
            # is that simplified Newton converges to the same stage fixed point
            # regardless of the iteration matrix, so a staler J only costs
            # convergence RATE. That holds only in the limit of full
            # convergence. `newton_iters` is a small fixed count (3 for the
            # standard-DAE problems), so the iterates are deliberately
            # under-converged and the iteration matrix DOES move the answer.
            # Sharing the factor changed every standard-DAE result at an
            # unchanged step count -- POLLU 4.66e-12 -> 1.70e-11 (3.7x worse) --
            # and passed the drift gate only because that ratio sits inside the
            # [0.1, 10] band. It also made Robertson look 14x BETTER, which was
            # luck: a perturbed Richardson estimate shifted step selection and
            # landed nearer the reference at t_final. Re-freezing at u_h1
            # reproduces the baseline exactly on all four problems.
            J0 = J(u)                          # frozen for the full step + first half
            half = 0.5 * h_use
            if doubling_loop == "scan":
                def substep(previous, index):
                    # Full step and first half both start at u. Only the
                    # second half continues from the previous endpoint.
                    start = lax.cond(index == 2, lambda _: previous,
                                     lambda _: u, operand=None)
                    jacobian = lax.cond(index == 2, lambda _: J(start),
                                        lambda _: J0, operand=None)
                    width = jnp.where(index == 0, h_use, half)
                    if newton_diagnostics:
                        endpoint, points, slopes, counts = _stage_newton(
                            start, width, _factor_M(jacobian, width))
                        return endpoint, (endpoint, points, slopes, counts)
                    endpoint, points, slopes = _stage_newton(
                        start, width, _factor_M(jacobian, width))
                    return endpoint, (endpoint, points, slopes)

                if newton_diagnostics:
                    _, (endpoints, points, slopes, root_counts) = lax.scan(
                        substep, u, jnp.arange(3), unroll=1)
                    trial_stage = _merge_counts(_merge_counts(root_counts[0], root_counts[1]), root_counts[2])
                else:
                    _, (endpoints, points, slopes) = lax.scan(
                        substep, u, jnp.arange(3), unroll=1)
                u_full, u_h1, u_half = endpoints
                Y_full, Y_h1, Y_h2 = points
                K_full, K_h1, K_h2 = slopes
            else:
                lu_full = _factor_M(J0, h_use)
                lu_half = _factor_M(J0, half)
                policy_end = (jnp.where(h_use == step_end-t, step_end, t+h_use)
                              if newton_policies else None)
                policy_middle = t+half if newton_policies else None
                if newton_diagnostics:
                    u_full, Y_full, K_full, counts_full = _stage_newton(u, h_use, lu_full, stage_time=t, stage_endpoint_time=policy_end)
                    u_h1, Y_h1, K_h1, counts_h1 = _stage_newton(u, half, lu_half, stage_time=t, stage_endpoint_time=policy_middle)
                    u_half, Y_h2, K_h2, counts_h2 = _stage_newton(
                        u_h1, half, _factor_M(J(u_h1), half),
                        stage_time=policy_middle, stage_endpoint_time=policy_end)
                    trial_stage = _merge_counts(_merge_counts(counts_full, counts_h1), counts_h2)
                else:
                    u_full, Y_full, K_full = _stage_newton(u, h_use, lu_full, stage_time=t, stage_endpoint_time=policy_end)
                    u_h1, Y_h1, K_h1 = _stage_newton(u, half, lu_half, stage_time=t, stage_endpoint_time=policy_middle)  # first half
                    u_half, Y_h2, K_h2 = _stage_newton(
                        u_h1, half, _factor_M(J(u_h1), half),
                        stage_time=policy_middle, stage_endpoint_time=policy_end)  # own J
            coarse_endpoint = u_full
            err_vec = u_full - u_half
            scale = atol + rtol * jnp.maximum(jnp.abs(u), jnp.abs(u_half))
            err_squared = jnp.mean((err_vec / scale) ** 2)
            # At exact agreement the following step-growth cap is locally
            # constant. Keep sqrt's inactive derivative finite too: clamping
            # *after* sqrt(0) leaves 0*inf in a JVP and poisons later steps.
            err_root = jnp.sqrt(jnp.where(err_squared > 0., err_squared, 1.))
            err = jnp.where(err_squared > 0., err_root, 0.) / rich_denom
            err = jnp.maximum(err, 1e-300)
            bad = jnp.any(~jnp.isfinite(u_full)) | jnp.any(~jnp.isfinite(u_half))
            accept = ((err <= 1.0) & (~bad)) | finished
            # If Ufull = y + C*h**(p+1), then Uhalf = y + C*h**(p+1)/2**p.
            # Subtract (Ufull-Uhalf)/(2**p-1) to cancel that leading error.
            # Adding it instead doubles the half-step error. Extrapolation
            # raises the order only where the stages have converged and the
            # local error expansion applies; stiff/physicality gates are separate.
            if doubling_extrapolate:
                u_full = jnp.where(bad, u, u_half - err_vec / rich_denom)
            else:
                u_full = jnp.where(bad, u, u_half)
            # Bound the input before the negative power as well as the output.
            # Below this threshold growth is capped, with zero derivative;
            # err**(-ctrl_exp-1) at the tiny error floor would overflow first.
            growth_floor = (safety / max_factor) ** (p_order + 1)
            factor = safety * jnp.maximum(err, growth_floor) ** (-ctrl_exp)
            factor = jnp.clip(factor, min_factor, max_factor)
            factor = jnp.where(bad, 0.25, factor)
            h_next = jnp.clip(h_use * factor, h_min, jnp.inf)

        if stage_ad == "implicit":
            # A failed companion or nonfinite estimator must shrink and retry,
            # rather than feeding NaN into the following step-size proposal.
            invalid_trial = (~jnp.isfinite(h_next)) | jnp.any(~jnp.isfinite(u_full))
            accept = accept & (~invalid_trial)
            h_next = jnp.where(invalid_trial, jnp.maximum(h_min, .25*h_use), h_next)
            err_prev_new = jnp.where(accept, err_prev_new, err_prev)
        # Validate before changing carry, emitted samples or accepted tape.
        checked_time = jnp.where(h_use == step_end-t, step_end, t+h_use)
        if sampled:
            if mode == "doubling":
                output_stages = jnp.concatenate((K_full, K_h1, K_h2), axis=0)
            else:
                output_stages = Kst
            polynomial = h_use * (dense_coefficients @ output_stages)

            def check_trial(_):
                endpoint_ok = state_admissible(checked_time, u_full, u, h_use)
                def more_pending(state):
                    index, _, good = state
                    query = output_times[jnp.minimum(index, n_output-1)]
                    return good & (index < n_output) & (query <= checked_time)
                def check_sample(state):
                    index, values, good = state
                    query = output_times[index]
                    theta = (query-t)/h_use
                    value = polynomial[-1]
                    for k in range(polynomial.shape[0]-2, -1, -1):
                        value = polynomial[k] + theta*value
                    value = u + theta*value
                    if not doubling_extrapolate:
                        value = twohalf_dense_value(theta, u, u_h1, u_half, h_use, K_h1, K_h2)
                    value = jnp.where(query == checked_time, u_full, value)
                    # The endpoint was already checked; reuse that decision.
                    sample_ok = lax.cond(query == checked_time,
                        lambda _: endpoint_ok,
                        lambda _: state_admissible(query, value, u, h_use), operand=None)
                    return index+1, values.at[index].set(value), good & sample_ok
                index, values, good = lax.while_loop(more_pending, check_sample,
                    (n_saved, ys_buf, endpoint_ok))
                return good, index, values

            physical_ok, checked_saved, checked_values = lax.cond(
                accept & ~finished, check_trial,
                lambda _: (jnp.bool_(True), n_saved, ys_buf), operand=None)
        else:
            physical_ok = lax.cond(accept & ~finished,
                lambda _: state_admissible(checked_time, u_full, u, h_use),
                lambda _: jnp.bool_(True), operand=None)
        def check_stages(_):
            if mode == "doubling":
                middle = t + half
                return (stages_admissible(t, h_use, checked_time, Y_full, u, K_full, coarse_endpoint)
                        & stages_admissible(t, half, middle, Y_h1, u, K_h1, u_h1)
                        & stages_admissible(middle, half, checked_time, Y_h2, u_h1, K_h2, u_half)
                        & state_admissible(checked_time, coarse_endpoint, u, h_use)
                        & state_admissible(middle, u_h1, u, half)
                        & state_admissible(checked_time, u_half, u_h1, half))
            return stages_admissible(t, h_use, checked_time, Yst, u, Kst, u_full)

        physical_ok &= lax.cond(accept & ~finished & physical_ok, check_stages,
                                lambda _: jnp.bool_(True), operand=None)
        guard_rejected = accept & ~finished & ~physical_ok
        accept = accept & physical_ok
        h_next = jnp.where(guard_rejected, jnp.maximum(h_min, .25*h_use), h_next)
        err_prev_new = jnp.where(accept, err_prev_new, err_prev)

        # Use the existing diagonal loss scales only when there is a
        # corresponding net drain. Equilibrated rows can have stiff
        # diagonals without moving on the fast time scale.
        if predict_loss:
            loss = -jnp.diag(J0)
            velocity = f(u)
            draining = ((u > 0.) & (velocity < 0.) & (loss > 0.)
                        & (-velocity >= (0.5 * loss) * u))
            rate = jnp.max(jnp.where(draining, loss, 0.))
            # Scalar Radau IIA has a negative internal stage by h*k=6.
            # Four decay times give headroom below the first sign change.
            active = (h_next * rate > 4.) & (rate > 0.) & accept
            cap = 4. / jnp.where(active, rate, 1.)
            h_next = jnp.where(active, jnp.maximum(h_min, cap), h_next)
            if sampled and n_output > 2:
                # When a fast mode is stationary, the endpoint test can
                # allow large steps across slower observations. Limit the
                # relative motion of resolved drains using the nominal
                # extension order. Leave absolute-tolerance tails alone.
                relative_scale = rtol * jnp.abs(u)
                quiet = jnp.abs(velocity) * h_next <= atol + relative_scale
                stationary = jnp.max(jnp.where(quiet, loss, 0.))
                negative_decay = ((u < 0.) & (velocity > 0.) & (loss > 0.)
                                  & (velocity >= (0.5 * loss) * (-u)))
                resolved = (draining | negative_decay) & (relative_scale > atol)
                slow = jnp.max(jnp.where(resolved, loss, 0.))
                relative = jnp.min(jnp.asarray(rtol))
                radius = jnp.where(relative > 0., relative, 1.) ** (1. / p_order)
                protect = (accept & (stationary > 4. * slow)
                           & (slow > 0.) & (h_next * slow > radius))
                reading_cap = radius / jnp.where(protect, slow, 1.)
                h_next = jnp.where(protect, jnp.maximum(h_min, reading_cap), h_next)

        if controller_ad == "frozen":
            h_next = lax.stop_gradient(h_next)
            err_prev_new = lax.stop_gradient(err_prev_new)
        u_new = jnp.where(accept & (~finished), u_full, u)
        proposed_time = jnp.where(h_use == step_end-t, step_end, t+h_use)
        t_new = jnp.where(accept & (~finished), proposed_time, t)

        should_save = accept & (~finished)
        if sampled:
            n_saved, ys_buf = lax.cond(should_save,
                lambda _: (checked_saved, checked_values),
                lambda _: (n_saved, ys_buf), operand=None)
        else:
            # The scratch slot is overwritten by the next accepted step and
            # excluded from the valid prefix if the trial is rejected.
            ts_buf = ts_buf.at[n_saved].set(t_new)
            ys_buf = ys_buf.at[n_saved].set(u_new)
            n_saved = n_saved + should_save.astype(jnp.int64)
        n_acc = n_acc + (accept & (~finished)).astype(jnp.int64)
        n_rej = n_rej + ((~accept) & (~finished)).astype(jnp.int64)

        finished_new = finished | (t_new >= tf)
        h_new = jnp.where(finished_new, h, h_next)

        carry = (t_new, u_new, h_new, n_saved, n_acc, n_rej,
                 finished_new, ts_buf, ys_buf, tf, err_prev_new)
        if newton_diagnostics:
            trial = jnp.stack((trial_stage, trial_companion))
            active = ~finished
            total_all = _merge_counts(totals[0], jnp.where(active, trial, 0.))
            total_accepted = _merge_counts(totals[1], jnp.where(active & accept, trial, 0.))
            total_rejected = _merge_counts(totals[2], jnp.where(active & ~accept, trial, 0.))
            carry = (*carry, lax.stop_gradient(jnp.stack((total_all, total_accepted, total_rejected))))
        if record_adjoint:
            # Only successful accepted roots enter the derivative tape. This
            # records values; it does not replay or alter any trial arithmetic.
            record = dict(u=u, t=t, proposal=h, first_trial=first_trial,
                          stages=output_stages, sample_start=saved_before,
                          sample_end=n_saved)
            if adjoint_stage_storage == 'recompute':
                # Keep exact accepted states and geometry; the unchanged stage
                # algorithm can reconstruct roots without controller replay.
                record.pop('stages')
            tape = lax.cond(should_save,
                lambda old: jax.tree_util.tree_map(
                    lambda array, value: array.at[accepted_before].set(value), old, record),
                lambda old: old, tape)
            return carry, tape
        return carry

    def cond_fn(carry):
        if record_adjoint:
            carry = carry[0]
        # Run only until t_final is reached (or the output buffer is full).
        # A fixed-length lax.scan(length=max_steps) would instead iterate ALL
        # max_steps every call -- and even the frozen tail past t_final pays XLA
        # dispatch (~30 us/iter), so wall time scaled with max_steps, NOT the
        # real step count (a 2-var Lotka run cost the same at 812 or 2581 steps).
        # lax.while_loop exits at the actual accepted-step count -> ~10x less
        # wall on low-step/high-max_steps runs, bit-identical trajectory.
        finished = carry[6]
        n_saved = carry[3]
        n_acc, n_rej = carry[4], carry[5]
        # Bound BOTH accepted steps (buffer capacity) AND total iterations. The
        # second guard is essential: n_saved advances only on ACCEPT, so a
        # controller stuck in a reject-loop (e.g. a mis-calibrated estimate that
        # keeps err>1 at h_min) would otherwise spin forever. iter_cap caps the
        # total work at a generous multiple of the buffer.
        used_slots = n_acc+1 if sampled else n_saved
        return ((~finished) & (used_slots < max_steps)
                & ((n_acc + n_rej) < iter_cap))

    @jax.jit
    def solve(u0, t0, tf_, h0):
        u0 = jnp.asarray(u0, dtype=jnp.float64)
        if sampled:
            nbuf = n_output
            grid_valid = (t0 == output_times[0]) & (tf_ == output_times[-1])
            ts_buf = output_times
            ys_buf = jnp.full((nbuf, n), jnp.nan).at[0].set(
                jnp.where(grid_valid, u0, jnp.nan))
        else:
            nbuf = max_steps + 1
            grid_valid = jnp.bool_(True)
            ts_buf = jnp.zeros(nbuf, dtype=jnp.float64).at[0].set(t0)
            ys_buf = jnp.zeros((nbuf, n), dtype=jnp.float64).at[0].set(u0)
        initial_ok = state_admissible(jnp.asarray(t0, jnp.float64), u0)
        grid_valid = grid_valid & initial_ok
        u0 = jnp.where(initial_ok, u0, jnp.full_like(u0, jnp.nan))
        ys_buf = ys_buf.at[0].set(jnp.where(grid_valid, u0, jnp.nan))
        carry0 = (jnp.asarray(t0, jnp.float64), u0,
                  jnp.asarray(h0, jnp.float64),
                  grid_valid.astype(jnp.int64), jnp.int64(0), jnp.int64(0),
                  (~grid_valid) | (tf_ == t0), ts_buf, ys_buf, jnp.asarray(tf_, jnp.float64),
                  jnp.float64(1.0))          # err_prev init (predictive controller)
        if newton_diagnostics:
            carry0 = (*carry0, jnp.zeros((3, 2, 4), dtype=jnp.float64))
        if record_adjoint:
            carry0 = (carry0, empty_tape(max_steps, n, tape_stages,
                                         storage=adjoint_stage_storage))
        carry = lax.while_loop(cond_fn, _do_step, carry0)
        if record_adjoint:
            carry, tape = carry
        if newton_diagnostics:
            carry, totals = carry[:-1], carry[-1]
        (t_f, u_f, h_f, n_saved, n_acc, n_rej, fin, ts_buf, ys_buf, _tf,
         _errprev) = carry
        result = {
            "ts": ts_buf, "ys": ys_buf,
            "n_saved": n_saved, "n_accepted": n_acc, "n_rejected": n_rej,
            "t_final": t_f,
            "finished": fin & grid_valid & ((n_saved == n_output) if sampled else True),
            "y_final": u_f, "sample_mask": jnp.arange(nbuf) < n_saved,
        }
        if newton_diagnostics:
            result['newton_diagnostics'] = dict(zip(
                ('all', 'accepted', 'rejected'), lax.stop_gradient(totals)))
        return (result, tape) if record_adjoint else result

    def replay_accepted_stages(u, h_use):
        # This opt-in numerical callback repeats exactly the accepted primal
        # stage arithmetic. It never repeats trial acceptance or the controller.
        # In particular the second half retains its OWN frozen Jacobian and
        # every stage retains the original seed, Newton options and root guard.
        if mode == "doubling":
            J0 = J(u)
            half = 0.5 * h_use
            if doubling_loop == "scan":
                def substep(previous, index):
                    start = lax.cond(index == 2, lambda _: previous,
                                     lambda _: u, operand=None)
                    jacobian = lax.cond(index == 2, lambda _: J(start),
                                        lambda _: J0, operand=None)
                    width = jnp.where(index == 0, h_use, half)
                    endpoint, _, slopes = _stage_newton(
                        start, width, _factor_M(jacobian, width), collect_counts=False)
                    return endpoint, (endpoint, slopes)

                _, (endpoints, slopes) = lax.scan(
                    substep, u, jnp.arange(3), unroll=1)
                u_full, u_h1, u_half = endpoints
                K_full, K_h1, K_h2 = slopes
            else:
                lu_full = _factor_M(J0, h_use)
                lu_half = _factor_M(J0, half)
                u_full, _, K_full = _stage_newton(u, h_use, lu_full, collect_counts=False)
                u_h1, _, K_h1 = _stage_newton(u, half, lu_half, collect_counts=False)
                u_half, _, K_h2 = _stage_newton(
                    u_h1, half, _factor_M(J(u_h1), half), collect_counts=False)
            return jnp.concatenate((K_full, K_h1, K_h2), axis=0)
        return rk_step_stages(u, h_use, collect_counts=False)[2]

    if record_adjoint:
        discrete = make_discrete_solve(
            solve, f, n=n, tableau=A, weights=b, rich_denom=rich_denom,
            mode=mode, dense_coefficients=dense_coefficients,
            output_times=output_times, h_min=h_min,
            step_boundaries=(step_boundaries if has_boundaries else None),
            stage_linear_solve=stage_linear_solve,
            stage_linear_layout=stage_linear_layout,
            stage_rhs=stage_rhs,
            stage_tangent_batch_size=stage_tangent_batch_size,
            tape_bytes=tape_bytes, tape_budget=adjoint_tape_bytes,
            stage_storage=adjoint_stage_storage,
            stage_replay=(replay_accepted_stages
                          if adjoint_stage_storage == 'recompute' else None))
        if newton_diagnostics:
            @jax.jit
            def with_stopped_diagnostics(u0, t0, tf, h0):
                result = discrete(u0, t0, tf, h0)
                # Outside the custom-VJP boundary: a diagnostics-only objective
                # passes ZERO metadata cotangents to its unchanged failure rule.
                return dict(result, newton_diagnostics=jax.tree_util.tree_map(
                    lax.stop_gradient, result['newton_diagnostics']))
            return with_stopped_diagnostics
        return discrete
    return solve


# ---------------------------------------------------------------------------
# Fast/slow partition helper (build-time, static)
# ---------------------------------------------------------------------------
def auto_fast_mask(J, u0, *, rel_threshold=1.0 / 8.0, sample_states=None):
    """Heuristic fast/slow split for ``mode="schur"``.

    A component is FAST if its Jacobian self-timescale ``|J_ii|`` (largest over
    the sampled states) exceeds ``rel_threshold`` times the maximum ``|J_ii|``.
    Computed once in numpy at build time so the fast/slow block shapes stay
    static under JIT.

    Args:
        J: exact Jacobian callable J(x) -> [n, n].
        u0: initial state (and default sample point).
        rel_threshold: fast cut as a fraction of the stiffest diagonal.
        sample_states: optional extra states to sample the Jacobian at (the
            stiffest direction can vary along the trajectory).

    Returns:
        length-n numpy bool array, True on fast components.
    """
    states = [np.asarray(u0, dtype=float)]
    if sample_states is not None:
        states += [np.asarray(s, dtype=float) for s in sample_states]
    diag = None
    for s in states:
        d = np.abs(np.diag(np.asarray(J(jnp.asarray(s)), dtype=float)))
        diag = d if diag is None else np.maximum(diag, d)
    dmax = float(np.max(diag))
    if dmax <= 0.0:
        return np.zeros(len(diag), dtype=bool)
    return diag >= rel_threshold * dmax


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------
def solve_qb(K1, K2, u0, t0, tf, K3=None, *, h0=None, **kwargs):
    """One-shot: build (f, J) from tensors and integrate.

    Returns (ts, ys, info) with ts/ys trimmed to the valid (accepted) prefix
    (numpy arrays) and info a dict with step counts and the jitted solver.
    """
    K1 = jnp.asarray(K1, dtype=jnp.float64)
    n = K1.shape[0]
    f, J = make_qb_rhs(K1, K2, K3)
    if (kwargs.get("mode") == "schur" and kwargs.get("fast_mask") is None):
        kwargs["fast_mask"] = auto_fast_mask(J, u0)
    solver = build_integrator(f, J, n, **kwargs)
    if h0 is None:
        h0 = 1e-4 * (tf - t0)
    out = solver(jnp.asarray(u0, jnp.float64),
                 jnp.float64(t0), jnp.float64(tf), jnp.float64(h0))
    jax.block_until_ready(out["ys"])
    ns = int(out["n_saved"])
    ts = np.asarray(out["ts"])[:ns]
    ys = np.asarray(out["ys"])[:ns]
    info = {
        "n_accepted": int(out["n_accepted"]),
        "n_rejected": int(out["n_rejected"]),
        "n_saved": ns,
        "t_final": float(out["t_final"]),
        "solver": solver,
    }
    return ts, ys, info


def solve_ode(f, J, u0, t0, tf, *, h0=None, **kwargs):
    """Same as ``solve_qb`` but from user-supplied ``f`` and exact ``J``."""
    n = int(np.asarray(u0).shape[0])
    solver = build_integrator(f, J, n, **kwargs)
    if h0 is None:
        h0 = 1e-4 * (tf - t0)
    out = solver(jnp.asarray(u0, jnp.float64),
                 jnp.float64(t0), jnp.float64(tf), jnp.float64(h0))
    jax.block_until_ready(out["ys"])
    ns = int(out["n_saved"])
    ts = np.asarray(out["ts"])[:ns]
    ys = np.asarray(out["ys"])[:ns]
    info = {
        "n_accepted": int(out["n_accepted"]),
        "n_rejected": int(out["n_rejected"]),
        "n_saved": ns,
        "t_final": float(out["t_final"]),
        "solver": solver,
    }
    return ts, ys, info
