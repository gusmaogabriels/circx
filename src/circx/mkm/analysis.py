import time

import jax.numpy as jnp
from jax import jacrev, jit, vmap


def _stiffness_ratio(eigenvalues):
    """max|lambda| / min|nonzero lambda| (1.0 when <2 nonzero modes).

    Extracted verbatim from the original inline logic so rate_jacobian and
    stiffness_profile produce bit-identical stiffness ratios.
    """
    magnitudes = jnp.abs(eigenvalues)
    nonzero = magnitudes[magnitudes > 1e-30]
    if nonzero.shape[0] > 1:
        return jnp.max(nonzero) / jnp.min(nonzero)
    return jnp.array(1.0)


# ---------------------------------------------------------------------------
# Permutation-invariant stiffness measures (Soderlind, Jay & Calvo 2015)
#
# WHY THIS EXISTS.  `_stiffness_ratio` above is kept verbatim for history, but it
# is NOT a property of the problem.  d(M @ r)/dx is EXACTLY singular for both
# shipped mechanisms (dim null(M^T) = 4, the atom-conservation laws), so the true
# min|lambda| is 0 and the true ratio is infinite; the absolute `> 1e-30` filter
# instead picks a numerically-zero eigenvalue sitting at ~1e-3 * eps * |lambda|max.
# That roundoff level is basis-dependent: 300 exact similarity transforms
# P J P^T (a pure relabelling of species) move the returned value by 4.9 decades
# on ethylene and 4.2 decades on CO2.  See KG [REF-16] / [REF-17].
#
# Soderlind, Jay & Calvo, BIT Numer. Math. 55(2):531-558 (2015),
# doi:10.1007/s10543-014-0503-3, Section 2, state the defect directly: "the
# stiffness ratio breaks down for singular matrices, for which the
# characterization is simply misleading."  Their replacement is the STIFFNESS
# INDICATOR built from logarithmic norms,
#
#     sigma[A] = (m[A] + M[A]) / 2,
#
# where M[A] is the logarithmic norm (upper) and m[A] the lower logarithmic
# norm.  In the 2-norm these are the extreme eigenvalues of the symmetric part
# He(A) = (A + A^T)/2, so sigma is the MEAN of the extreme eigenvalues of He(A).
# The reference timescale is dt = -1/sigma and the dimensionless stiffness
# factor over an integration interval of length T is T/dt = -T*sigma.
#
# Properties, all of which the eigenvalue ratio lacks:
#   * PERMUTATION INVARIANT, exactly in exact arithmetic and to a few ulp in
#     float64.  He(P A P^T) = P He(A) P^T for any permutation (indeed any
#     orthogonal) P, and eigenvalues of a symmetric matrix are invariant under
#     orthogonal similarity.  MEASURED over 300 exact similarity transforms at a
#     real nondimensional trajectory state: relative spread 2.5e-15 (ethylene,
#     20 distinct float64 values of 300) and 4.0e-15 (CO2, 23 of 300), i.e.
#     1.1e-15 and 1.7e-15 DECADES -- not bitwise identical, because LAPACK's
#     tridiagonal reduction sums in index order, but 15 orders below the
#     3.93 / 3.99 decades the eigenvalue ratio moves on the same matrices.
#   * Well defined on singular A: a zero eigenvalue of He(A) is a legitimate
#     value, not a divide-by-roundoff.
#   * One `eigvalsh` per state, cheaper and better conditioned than `eigvals`.
#   * Signed: it distinguishes forward from reverse time (sigma[-A] = -sigma[A]),
#     so a dissipative problem gives sigma < 0 and a finite positive stiffness
#     factor, while an unstable one is flagged rather than silently scored.
#
# THE OBJECTION THAT IS NOT FULLY BEATEN.  Higham & Trefethen, BIT 33(2):285-303
# (1993), doi:10.1007/BF01989751, abstract: "stiffness cannot properly be
# characterized in terms of the eigenvalues of the Jacobian, because stiffness is
# a transient phenomenon whereas the significance of eigenvalues is asymptotic."
# They reject eigenvalue ratios AS SUCH.  The logarithmic-norm indicator is not
# an eigenvalue ratio and is not asymptotic -- M[A] is exactly the initial growth
# rate of ||exp(At)|| at t = 0+, i.e. a transient quantity, which is the part of
# the objection it does answer.  But it is still a LOCAL, FROZEN-JACOBIAN
# quantity, so it does not capture solution- or tolerance-dependent stiffness.
# Report it as a stiffness INDICATOR with the interval T attached, never as "the
# stiffness" of the problem.  `spectral_ratio` below is provided only so that
# the historical eigenvalue-ratio numbers can be recomputed rank-awarely for
# like-for-like comparison; it inherits the Higham-Trefethen objection in full.
# ---------------------------------------------------------------------------


def hermitian_part(J):
    """He(J) = (J + J^T)/2, the symmetric part whose spectrum gives m[J], M[J]."""
    J = jnp.asarray(J)
    return 0.5 * (J + J.T)


def log_norm_bounds(J):
    """Lower and upper logarithmic norms of J in the 2-norm.

    Returns (m, M) = (lambda_min(He(J)), lambda_max(He(J))).  These bound the
    transient growth exactly: exp(m*t) <= ||exp(J t)|| <= exp(M*t) for t >= 0,
    with M[J] the initial growth rate d/dt ||exp(Jt)|| at t = 0+.
    """
    w = jnp.linalg.eigvalsh(hermitian_part(J))
    return w[0], w[-1]


def stiffness_indicator(J, t_span=1.0):
    """Soderlind-Jay-Calvo stiffness indicator and dimensionless stiffness factor.

    Args:
        J: Jacobian (n x n), real.
        t_span: length of the integration interval in the SAME time unit as J.
            For a nondimensionalised reactor integrated over xi in [0,1] this is
            1.0; for Robertson on (0, 1e11) it is 1e11.

    Returns:
        dict with
            m, M: lower/upper logarithmic norms (2-norm), units 1/time
            sigma: (m + M)/2, the stiffness indicator, units 1/time
            dt_ref: reference timescale -1/sigma (inf if sigma >= 0)
            stiffness_factor: T/dt_ref = -T*sigma, dimensionless.  <= 0 means the
                problem is not dissipative in the mean at this state, which is a
                finding, not a stiffness score.
            nonnormality: ||J J^T - J^T J||_F / ||J||_F^2, 0 for normal J.  The
                indicator is exact for any J, but a large value is the reason the
                eigenvalue ratio and this quantity cannot be interconverted.
    """
    J = jnp.asarray(J)
    m, M = log_norm_bounds(J)
    sigma = 0.5 * (m + M)
    dt_ref = jnp.where(sigma < 0, -1.0 / sigma, jnp.inf)
    fro = jnp.linalg.norm(J)
    comm = jnp.linalg.norm(J @ J.T - J.T @ J)
    nonnormality = jnp.where(fro > 0, comm / fro ** 2, 0.0)
    return {
        'm': m, 'M': M, 'sigma': sigma, 'dt_ref': dt_ref,
        'stiffness_factor': -t_span * sigma,
        'nonnormality': nonnormality,
    }


def spectral_ratio(eigenvalues, rel_floor=1e-12):
    """RANK-AWARE eigenvalue ratio: max|lambda| / min|lambda| over modes above
    rel_floor * max|lambda|.

    This is `_stiffness_ratio` with the meaningless ABSOLUTE 1e-30 cutoff
    replaced by a RELATIVE one, so that the exactly-zero modes forced by
    conservation laws (dim null(M^T) = 4 here) are dropped instead of being
    resolved at roundoff.  It is provided ONLY to recompute historical numbers
    on a defensible basis; it is still an eigenvalue ratio and therefore still
    subject to Higham & Trefethen (1993).  It is invariant under similarity in
    exact arithmetic but NOT in floating point.  Prefer `stiffness_indicator`.

    AND THE FLOOR IS ARBITRARY.  MEASURED over the distinct trajectory states
    (median), sweeping rel_floor:

        floor   1e-20    1e-18    1e-16    1e-14    1e-12    1e-10    1e-8
        eth   6.39e17  2.64e17  6.75e08  6.74e08  6.74e08  6.74e08  2.32e07
        co2   2.61e19  1.09e14  5.37e13  3.73e13  3.38e11  4.84e09  6.27e07

    Ethylene has a genuine spectral gap: a five-decade PLATEAU at 6.74e8, so the
    value is well defined there.  CO2 has NO plateau -- every decade of floor
    moves the answer, 13 decades in total -- because its Jacobian has ~8 of 23
    modes below 1e-12 relative (mean numerical rank 15.4) against the 4 forced by
    conservation.  Any "robust stiffness ratio" quoted for CO2 is a statement
    about the floor, not about the problem.  This is why KG [REF-16] reports
    co2 3.8e13 (floor ~1e-14) while [MECH-75] reports ~1e10-1e11 (floor 1e-12):
    both are "rank-aware", and they disagree by two decades.
    """
    magnitudes = jnp.abs(jnp.asarray(eigenvalues))
    top = jnp.max(magnitudes)
    kept = magnitudes[magnitudes > rel_floor * top]
    if kept.shape[0] > 1:
        return jnp.max(kept) / jnp.min(kept)
    return jnp.array(1.0)


def stiffness_indicator_profile(mkm, mparams, trajectory_xs, theta, t_span=1.0):
    """`stiffness_indicator` at every point of a trajectory.

    Same batched-Jacobian idiom as `stiffness_profile` (one compile, vmapped).
    Pass NONDIMENSIONAL mparams and states (KG TRAP-8) and DISTINCT trajectory
    rows only (KG TRAP-10: the shipped trajectories are padded, 711 of 2001 rows
    distinct on CO2 and 647 of 2001 on ethylene).

    Returns dict of arrays (n_points,): m, M, sigma, dt_ref, stiffness_factor,
    nonnormality, plus 'Js'.
    """
    trajectory_xs = jnp.asarray(trajectory_xs)
    f = lambda x_: jnp.dot(mkm.M, mkm.r(mparams, [x_, theta]))
    Js = jit(vmap(jacrev(f)))(trajectory_xs)

    He = 0.5 * (Js + jnp.swapaxes(Js, -1, -2))
    w = jnp.linalg.eigvalsh(He)                      # ascending, batched
    m = w[:, 0]
    M = w[:, -1]
    sigma = 0.5 * (m + M)
    dt_ref = jnp.where(sigma < 0, -1.0 / sigma, jnp.inf)
    fro = jnp.linalg.norm(Js, axis=(-2, -1))
    comm = jnp.linalg.norm(Js @ jnp.swapaxes(Js, -1, -2)
                           - jnp.swapaxes(Js, -1, -2) @ Js, axis=(-2, -1))
    nonnormality = jnp.where(fro > 0, comm / fro ** 2, 0.0)
    return {
        'm': m, 'M': M, 'sigma': sigma, 'dt_ref': dt_ref,
        'stiffness_factor': -t_span * sigma,
        'nonnormality': nonnormality, 'Js': Js,
    }


def rate_jacobian(mkm, mparams, x, theta):
    """Compute Jacobian of M @ r(x) w.r.t. x and its eigenvalues.

    Args:
        mkm: kinetic model with .M and .r() (model or pssh instance)
        mparams: model parameters (list, first element is log rate constants)
        x: state vector (n_species,)
        theta: temperature or scalar parameter passed to r()

    Returns:
        dict with:
            J: Jacobian matrix (n_species x n_species)
            eigenvalues: eigenvalues of J (complex)
            stiffness_ratio: max|lambda| / min|nonzero lambda|
    """
    f = jit(lambda x_: jnp.dot(mkm.M, mkm.r(mparams, [x_, theta])))
    J = jacrev(f)(x)
    eigenvalues = jnp.linalg.eigvals(J)
    stiffness_ratio = _stiffness_ratio(eigenvalues)
    return {'J': J, 'eigenvalues': eigenvalues, 'stiffness_ratio': stiffness_ratio}


def stiffness_profile(mkm, mparams, trajectory_xs, theta):
    """Compute stiffness ratio along a trajectory.

    Args:
        mkm: kinetic model with .M and .r()
        mparams: model parameters
        trajectory_xs: array of shape (n_points, n_species)
        theta: temperature or scalar parameter

    Returns:
        dict with:
            stiffness_ratios: array of stiffness ratios per point
            eigenvalues: list of eigenvalue arrays per point
            max_eigenvalue: array of max |eigenvalue| per point
            min_eigenvalue: array of min nonzero |eigenvalue| per point
    """
    trajectory_xs = jnp.array(trajectory_xs)
    n_points = trajectory_xs.shape[0]

    # Batched Jacobian, compiled ONCE (owner idiom: jit(vmap(jacrev(f)))).
    # The previous code called rate_jacobian() per point, and rate_jacobian
    # rebuilds `jit(lambda ...)` on every call — a fresh function hash each
    # time, so JAX recompiled the Jacobian at EVERY trajectory point (the
    # documented jit-in-loop gotcha: ~71 ms/pt of pure recompile). vmapping a
    # single jacrev(f) over the trajectory compiles one batched kernel and
    # returns the identical per-point Jacobians (AD values are jit-invariant).
    f = lambda x_: jnp.dot(mkm.M, mkm.r(mparams, [x_, theta]))
    Js = jit(vmap(jacrev(f)))(trajectory_xs)     # (n_points, n_sp, n_sp)

    stiffness_ratios = []
    eigenvalues_list = []
    max_eig = []
    min_eig = []

    for i in range(n_points):
        # eigvals kept per-matrix (bit-identical to the original per-point call;
        # the dynamic nonzero-magnitude mask below is not vmap-able anyway).
        eigenvalues = jnp.linalg.eigvals(Js[i])
        stiffness_ratios.append(_stiffness_ratio(eigenvalues))
        eigenvalues_list.append(eigenvalues)
        magnitudes = jnp.abs(eigenvalues)
        nonzero = magnitudes[magnitudes > 1e-30]
        if nonzero.shape[0] > 0:
            max_eig.append(jnp.max(nonzero))
            min_eig.append(jnp.min(nonzero))
        else:
            max_eig.append(jnp.array(0.0))
            min_eig.append(jnp.array(0.0))

    return {
        'stiffness_ratios': jnp.array(stiffness_ratios),
        'eigenvalues': eigenvalues_list,
        'max_eigenvalue': jnp.array(max_eig),
        'min_eigenvalue': jnp.array(min_eig),
    }


def compare_integrators(reactor, y0, t0, t1, dt0=1e-1, solvers=None, saveat_n=100,
                        rtol=1e-3, atol=1e-7, max_steps=16384):
    """Run same reactor problem with multiple solvers, compare results.

    Uses diffrax directly so that fixed-step solvers (Euler) get a
    ConstantStepSize controller while adaptive solvers get PIDController.

    Args:
        reactor: reactor instance with .ode() method
        y0: initial state vector
        t0: start time
        t1: end time
        dt0: initial step size
        solvers: list of solver names, default ['euler', 'dopri5', 'tsit5', 'kvaerno5']
        saveat_n: number of save points
        rtol: relative tolerance for adaptive solvers
        atol: absolute tolerance for adaptive solvers
        max_steps: maximum number of integration steps

    Returns:
        dict of {solver_name: {'ts': array, 'ys': array, 'wall_time': float,
                                'n_steps': int, 'success': bool, 'error': str or None}}
    """
    from diffrax import (
        diffeqsolve, ODETerm, Dopri5, Tsit5, Kvaerno5, Euler,
        ImplicitEuler, Heun,
        PIDController, ConstantStepSize, SaveAt,
    )

    solver_classes = {
        'euler': Euler,
        'heun': Heun,
        'implicit_euler': ImplicitEuler,
        'dopri5': Dopri5,
        'tsit5': Tsit5,
        'kvaerno5': Kvaerno5,
    }
    # Fixed-step solvers have no error estimate
    fixed_step_solvers = {'euler', 'heun'}

    if solvers is None:
        solvers = list(solver_classes.keys())

    saveat = SaveAt(ts=jnp.linspace(t0, t1, saveat_n))
    term = ODETerm(reactor.ode)

    results = {}
    for solver_name in solvers:
        try:
            solver = solver_classes[solver_name]()
            if solver_name in fixed_step_solvers:
                controller = ConstantStepSize()
            else:
                controller = PIDController(rtol=rtol, atol=atol, pcoeff=0.2, icoeff=0.4)

            t_start = time.time()
            sol = diffeqsolve(
                term,
                solver,
                t0=t0,
                t1=t1,
                dt0=dt0,
                y0=y0,
                stepsize_controller=controller,
                saveat=saveat,
                max_steps=max_steps,
            )
            wall_time = time.time() - t_start
            results[solver_name] = {
                'ts': sol.ts,
                'ys': sol.ys,
                'wall_time': wall_time,
                'n_steps': int(sol.stats['num_steps']),
                'success': True,
                'error': None,
            }
        except Exception as e:
            results[solver_name] = {
                'ts': None,
                'ys': None,
                'wall_time': None,
                'n_steps': None,
                'success': False,
                'error': str(e),
            }

    # Compute pairwise accuracy comparisons between successful solvers
    successful = {k: v for k, v in results.items() if v['success']}
    if len(successful) > 1:
        names = list(successful.keys())
        comparisons = {}
        for i, name_a in enumerate(names):
            for name_b in names[i+1:]:
                ys_a = successful[name_a]['ys']
                ys_b = successful[name_b]['ys']
                # compare at shared save points (same saveat grid)
                diff = ys_a - ys_b
                max_diff = float(jnp.max(jnp.abs(diff)))
                rmse = float(jnp.sqrt(jnp.mean(diff**2)))
                rel_diff = float(jnp.max(jnp.abs(diff) / (jnp.abs(ys_a) + 1e-30)))
                comparisons[f'{name_a}_vs_{name_b}'] = {
                    'max_abs_diff': max_diff,
                    'rmse': rmse,
                    'max_rel_diff': rel_diff,
                }
        for r in results.values():
            r['comparisons'] = comparisons

    return results
