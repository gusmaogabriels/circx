# How fine a grid does the experiment need?

Choose the quantity you will report, such as a reaction extent in micromoles.
Compare successive predictions twice. First check the entire set of readings.
Then check how far the inferred quantity could move if the model were fitted
again. A change in gain can conceal a change in kinetics.

The checks below run on the host. Use them to choose a grid, then freeze that
grid before differentiating a fit. Check spatial resolution, coupled time
steps and transport substeps separately. Repeat the time check at the new
spatial resolution. Keep the physical experiment fixed throughout.

## From a reaction extent to a reading

For a control volume with stoichiometry $M$, the integrated molar balance is

$$
M\Delta\xi=\Delta n + \int (F_{\rm out}-F_{\rm in})\,dt.
$$

In a closed batch the flow term vanishes. A stirred tank can continue to
produce material at steady state while its outlet composition stays constant.
In plug flow, evaluate the local field at the probe or integrate over its
physical footprint. Selectivity, calibration, response time and collection
windows then determine the predicted readings. A gas composition and a
surface coverage usually have different observation functions.

Use [integrated states](adaptive.md) to carry an extent through the solve.
For an instrument that averages a piecewise linear signal, use the following
example with time in seconds and concentration in ppm.

```python
import numpy as np
import circx as cx

t = np.array([0., 0.1, 0.4, 0.5])
W = cx.exposure_weights(t, starts=[0.05, 0.2], widths=[0.0, 0.2])
coarse = W @ np.array([10., 12., 18., 20.])
fine = W @ np.array([10., 12.1, 18.4, 20.5])
change = cx.measurement_change(coarse, fine, sigma=[0.5, 1.0])
print(change.distance, change.marginal_max)
```

The first reading is instantaneous. The second averages 0.2 to 0.4 s.
Compute each matrix from the corresponding simulation times and the same
physical exposures. A constant matrix can multiply JAX arrays in a fit.
Apply detector dynamics and nonlinear response in the physical order.
No transfer delay is added. Extrapolation is rejected. Saving a waveform
too sparsely can hide structure within an exposure.

## Which dimensionless numbers matter?

| Question | Quantity | What to do |
| --- | --- | --- |
| Is the transport update admissible? | Courant number $\lvert u\rvert h/\Delta z$ and Fourier number $Dh/\Delta z^2$ | Check the actual fluxes, available inventory and boundary treatment. Here $h$ is the transport increment. |
| How long does the instrument observe? | Exposure $w/T$ and feature duration $L/T$ relative to time $T$ between readings | Apply the actual schedule, including its phase. |
| Does refinement change a record? | Joint distance $D_y$ divided by the chosen numerical budget | Refine if this ratio exceeds one. |
| Does a refit change the quantity of interest? | Absolute target shift divided by an allowed change in its physical units | Check both directions and reject unresolved targets. |

For independent readings, pass a scalar or vector of standard deviations
with `sigma`. For correlated measurements, pass a positive definite
`covariance` in the same order and units as the stacked record. Use the
same covariance on both grids. A range used to balance terms in a loss
function supplies no independent estimate of measurement noise.

Write $C=LL^\mathsf{T}$ for this covariance. The first argument supplies
synthetic data and the second supplies the model to refit. For predictions
$y_a,y_b$ at the same parameter values,

$$
d=L^{-1}(y_a-y_b),\qquad D_y=\|d\|_2.
$$

`distance` is $D_y$. Dividing by the square root of the reading count
gives a root mean square in whitened coordinates. `marginal_max` and
`worst_reading` instead use individual standard deviations and original
reading order. The numerical budget is an engineering choice. A hypothesis
test requires a decision rule and a noise model.

## What can a refit hide?

Use the Jacobian $J_b$ of the predicted **readings** with respect to the
fitted coordinates, including any adjustable gains and baselines. Specify
the target value $q$ and its gradient $g$ in those same coordinates.
For example $q$ may be an integral of a directional molar rate.

$$
A=L^{-1}J_b,\quad \delta p=A^+d,\quad
\delta q_{a\to b}=q_b-q_a+g_b^\mathsf{T}\delta p.
$$

Pass `jacobian=J_b`, `target_gradient=g_b` and
`target_change=q_b-q_a`. For a fitted parameter itself the direct change
is zero. The remaining distance is $\|d-A\delta p\|_2$. A small remainder
can coexist with a large change in the fitted parameter.

The singular value decomposition keeps singular values greater than
`rcond` times the largest. The default is double precision machine epsilon
times the larger matrix dimension. Scale the fit coordinates and inspect
the spectrum. Test alternative cutoffs near rank loss. A target gradient
outside the retained row space, up to roundoff, sets `estimable=False`,
`target_shift=None` and an infinite local standard deviation. More grid
points cannot recover a missing independent observation.

For an estimable target the influence vector is
$v_b=(A^+)^\mathsf{T}g_b$. Its length is the local standard deviation
with known covariance. A common perturbation $e$ of the whitened data
changes the discrepancy between fitted targets by $(v_b-v_a)^\mathsf{T}e$.
For $\|e\|_2\le R$, the worst absolute shift over both nominal records is

$$
\max(|\delta q_{a\to b}|,|\delta q_{b\to a}|)
 +R\|v_b-v_a\|_2 .
$$

This follows by aligning the perturbation with the difference in influences.
The result holds for fixed linearizations with unconstrained least squares.
`noise_radius` specifies the deterministic radius $R$. Omit it for the
nominal shifts alone. Refit nonlinear models explicitly when the step is
large, calibration is constrained, or parameters reach their bounds.
Numerical integration can affect the likelihood surface, as illustrated by
[Creswell and colleagues](https://arxiv.org/abs/2307.00749).

## Choose a grid

```python
plan = cx.refine_measurements(
    solve, observe, grid=initial_grid, sigma=reading_sd, budget=0.25,
    target=target, target_atol=0.001, noise_radius=1.0,
    consecutive=2, max_refinements=9,
)
if not plan.success:
    raise ArithmeticError(plan.reason)
```

- `solve(nodes)` returns a validated solution or `None` on numerical failure.
- `observe(solution, indices)` returns a one-dimensional record. The indices
  locate original nodes on the refined grid.
- `target(solution, indices)` returns the reading Jacobian, scalar target
  and target gradient. Omit both `target` and `target_atol` to check readings alone.
- `plan.changes` stores the larger of the two ratios at each comparison.
  Infinity indicates a missing comparison, a rejection or an unresolved
  target. Failure leaves `plan.solution` empty.

Run `python -m examples.instrument_fit` from the checkout for a complete
synthetic example. Two parallel paths consume the same initial inventory.
A detector that measures both products equally constrains the total.
Adding a selective product measurement makes the first extent locally
estimable. The example checks the accepted result against exact exposures
and an independent nonlinear refit. Agreement across successive grids is
empirical. Neither a continuum error bound nor a global identifiability
claim follows from passing the checks.

## Separate three clocks

A time step controls the numerical trajectory. The output interval controls
which part of that trajectory survives in the saved record. The instrument
has its own acquisition times and exposure widths. Refine the first two
independently while holding the third fixed. Where possible, evaluate the
observation operator before discarding states.

In the synthetic bed benchmark `benchmarks/verification/adaptive/fit_spacing.py`,
the fitting grid and the reference grid both advance at 1 ms. Retaining
the fitting trajectory every 4 ms can reverse the direction of a fitted
rate change relative to retaining it every 1 ms. Include any detector
response, calibration freedom and clock offsets used in the fit when
performing this check.

## Choose space, time and chemistry together

Use the host pilot when gas and surface probes may need different resolutions.
For example, for a target in moles and calibrated independent reading errors,

```python
plan = cx.resolve_experiment(
    solve, observe, grid=(8, 8), limits=(512, 512),
    sigma=reading_sd, budget=0.5, consecutive=2,
    target=target, target_atol=0.0005,
    reductions={"QE": try_equilibrium, "QSS": try_steady_state},
)
if not plan.success:
    raise ArithmeticError((plan.reason, plan.grid, plan.checks[-3:]))
```

Here `solve(nx, nt)` returns a physically validated solution, or `None` if
integration failed. The two positive counts must double at fixed geometry
and time horizon. Keep discrete feed transitions and all probe locations
aligned. Both `observe(solution)` and `target(solution)` use the same
physical schedule at every resolution. The target callback returns the
reading Jacobian, target value and gradient in the same fit coordinates
on all grids. Include every adjustable calibration term. If precision is
correlated, supply `covariance` in place of `sigma`.

Each round solves four combinations of space and time resolution. Both
spatial differences, both temporal differences and both diagonal differences
must fit the same allowances. The diagonals catch changes that add together.
The edges catch changes that cancel. A failure on just one axis doubles
that count. When both axes agree on pass or fail, double both for the next
round. By default two successive rectangles must pass. The result uses
the finest tested corner of the last rectangle. This procedure need not
find the cheapest grid. A failed solve or exhausted limit returns no solution.

Each entry in `plan.checks` gives the largest change divided by its allowance
for readings, refitted target and optionally sensitivities. A ratio above
one fails. An infinite target score can indicate that the data cannot
locally identify the target. Inspect the singular values and the observation
design before increasing the grid limits. The optional `jacobian_atol`
takes absolute tolerances broadcastable to the reading Jacobian, in reading
units per fitted coordinate. It checks changes in each entry directly.
The separate `noise_radius` criterion checks how the same perturbed data
would move the target in the two linearized fits.

### What permits a reduction?

For each proposed approximation, `try_equilibrium(nx, nt, full_solution)`
or its counterpart checks the local chemistry and returns a validated
reduced solve or `None`. For a general mechanism, use
`make_partition_screen` on the finite-rate states and check consistent
initial conditions, inventory constraints and algebraic residuals during
the reduced solve. The pilot compares every reduced corner with all four
full solutions and all other reduced corners. This tests the combined effect
of numerical and model changes against one budget. The first passing
candidate wins. If none passes, the full solution remains selected.
The local screen and reduction implementation are the caller's responsibility.

Run `python -m examples.experiment_resolution` and then
`python -m benchmarks.verification.adaptive.experiment_oracle` from the checkout.
The example uses one mobile gas species, two immobile intermediates and a
cumulative product on a periodic domain. It transports gas with limited
second-order upwinding and uses exact local reaction half-steps. All amounts
are normalized by a fixed 1 mol reference. The two probes average the gas
and first intermediate over 20 and 50 ms every 100 ms. The fit adjusts one
log multiplier on two irreversible reactions and one baseline per probe.

The local screen uses the largest absolute forward-minus-reverse rate
divided by their sum for quasi-equilibrium (QE). For quasi-steady state
(QSS) it uses the largest absolute intermediate storage rate divided by
total production plus consumption. Both limits are 0.05. Each relevant
relaxation rate times a chosen 0.1 s horizon must reach eight. These
illustrative thresholds only qualify a candidate for testing. The reduced
models conserve each fast pool and impose its algebraic ratios, retaining
intermediate inventory. They do not switch equations inside a time step.

The independent check propagates the continuous spatial Fourier modes,
integrates exposures and refits the predictions nonlinearly. The example
includes a negative control where the extent passes while a sensitivity
still misses the reference accuracy. These empirical criteria depend on
the experiment, parameter point and calibration. Recheck them as the fit
moves. Keep the chosen model and schedules fixed during differentiation.

## Physical uncertainty after a fit

Use `circx.physical_uncertainty` at a stationary interior fit. Supply the
Jacobian of the requested physical quantities with respect to **all**
scaled coordinates. Include nuisance columns even if a target has zero
direct dependence on a calibration parameter.

For example, let the fit coordinates be $H/(RT_0)$ and
$S/R-H/(RT_0)$. The following local calculation uses independent log-rate
observations with standard deviation 0.1. It reports $H$ in kJ per mole,
$S$ in joules per mole per kelvin and $G(T_0)$ in kJ per mole.

```python
import numpy as np
import circx as cx

T = np.array([350., 410., 480.])
# Form the exact cancellation in the third target before scaling.
D = np.array([[.410, 0.], [1., 1.]])
targets = (np.array([[1., 0.], [0., 1.], [1., -.410]]) @ D) * 8.314
W = np.column_stack((1 - 410 / T, np.ones_like(T))) / .1
u = cx.physical_uncertainty(
    W, targets, method="whitened_jacobian", score=np.zeros(2), rcond=1e-7
)
print(u.rank, u.stable, u.covariance)
```

At 410 K alone, only the third target is locally estimable. A target's
`leakage` is the fraction of its gradient outside the retained space.
`estimable` uses the requested cutoff. `stable` also requires estimability
a decade above and below it. Inspect `ranks`, `cutoffs` and `spectrum`.
Unresolved variances are infinite and their cross covariances are undefined.

Use `method="observed"` for the Hessian of the negative log likelihood,
`"expected"` for expected Fisher information or `"gauss_newton"` for
a Gauss–Newton matrix. The cutoff acts on singular values, or equivalently
its square acts on information eigenvalues. Prefer a whitened Jacobian
when available. Pass the gradient of the loss as `score`. For a mean
loss, pass `count` equal to the averaging divisor to restore the summed
score and information. Active bounds, nonstationarity and negative
curvature invalidate this interior approximation. Use profiles to check
nonlinear or weak directions.

A small raw score can coincide with an almost flat objective. In addition
to checking the largest absolute score component, the routine checks the
norm of the summed score in the retained information directions, dividing
each component by the corresponding singular value. For full positive
observed curvature this is the Newton decrement
$\sqrt{g^\mathsf{T}H^{-1}g}$. Both checks use `score_tol`. A unit change
can affect the raw score. A pass is local and can occur in a different
basin. Check multiple starts and the likelihood away from the optimum.

Numerical rank excludes singular values at or below
$8\epsilon\max(m,n)s_{\max}$ for a whitened matrix of shape $m$ by $n$.
For a supplied information matrix the analogous floor applies to its
eigenvalues before taking square roots. Here $\epsilon$ is float64 machine
precision.

### Checking rank-deficient fits

Suppose a measurement determines $x+y$ and the target is $x$.
Changing the parameters by $(h,-h)$ preserves the reading for every
$h$ and changes the target. Writing $y=sq$ with a small positive $s$
can make the projection error for $x$ arbitrarily small. The variance
of $x$ must still be unresolved.

At each deficient cutoff, a target that passes the numerical `null_tol`
test also needs a representation by the retained number of independent
input rows. CircX selects representative rows by pivoting on the retained
left singular vectors (eigenvectors for information matrices). It tests
the target against their span with integer elimination on the original
binary64 entries. This additional host calculation can cost more for a
large deficient system. A failed check withholds finite covariance.
Increasing `null_tol` cannot bypass it.

A small nonzero derivative may indicate a real dependence or roundoff
in a symbolic cancellation. CircX treats the supplied values literally.
As in the thermal example above, evaluate an analytically known zero
before applying a unit conversion. Avoid zeroing small derivatives by
magnitude. The check can conservatively reject a target if the data are
rounded or the selected rows do not span it. It cannot recover a
dependence lost before the call or establish nonlinear identifiability.

Compare fits in a common dimensionless basis. For a fixed nonsingular linear
map $q=Tz$, transform the whitened Jacobian and target rows to $J_q T$ and
$D_q T$. Transform the score to $T^\mathsf{T}g_q$ and information to
$T^\mathsf{T}I_q T$. A nonlinear map also adds score-dependent terms to
the observed Hessian away from a stationary point. Evaluate derivatives
directly in the reference basis when possible. A coordinate change cannot
recover digits already lost in a poorly scaled Jacobian or Gram matrix.

For correlated measurements with fixed positive definite covariance
$C$, whiten residuals and their Jacobian with the same factor. For
example, use `np.linalg.solve(np.linalg.cholesky(C), J)` for the
Jacobian. Include shared errors across replicates in $C$. If the noise
parameters are estimated, include them in the likelihood and information
matrix. Check interval coverage separately under plausible noise models.

## Which kinetic steps can be simplified during fitting?

Run `python examples/inverse_reduction.py` from a checkout with the
matching package installed. A transient feed drives a reversible uptake
followed by conversion through an intermediate. An independent matrix
solve generates six paired readings. Two later times test predictions.
The full fit estimates a conversion frequency and a detector gain.
The example asks which species can use pseudo-steady state (PSSH) and
which reversible reactions can use quasi-equilibrium (QE).

### Automatic discovery for one well-mixed cell

Pass a `circx.KineticDiscovery` instance as the first argument to
`fit_partitions` and omit both candidate lists. Supply a constant
species-by-reaction matrix $M$, directional rates $f,r$, initial state
in float64, time nodes, solver settings and an observation function.
Use the same physical units for the integration grid and `horizon`,
the shortest experimental or forcing time you want to protect.
The example uses 0.25 s. The two dimensionless cutoffs below are
experiment-specific screening choices.

For elementary mass action, use
[`RouteMassAction`](interface.md#automatic-elimination-for-mass-action)
as the rate law. Each trial compiles its own algebraic reconstruction.
The original finite fit, screens, refits and error budgets still determine
the selected partition. `SpatialDiscovery` repeats the local law with shared
coefficients and independent pools across cells. Keep general callbacks for
cell-specific coefficients. Try the prepared example from a checkout.

```python
from examples.inverse_reduction import run

fit = run(automatic=True, prefill=True, routes=True)
print(fit.pssh_species, fit.equilibrium_reactions)
print(fit.trials[-1].fits[-1].targets)
```

For net rates $v=f-r$, additive transport $u$ and $F=Mv+u$, the full
finite fit generates two families of proposals.

| Proposal | Absolute imbalance relative to total traffic | Relaxations within horizon $H$ |
| --- | --- | --- |
| PSSH for species $i$ | $\lvert F_i\rvert/(\sum_j\lvert M_{ij}\rvert(f_j+r_j)+\lvert u_i\rvert)$ | $-H\,\partial F_i/\partial y_i$ |
| QE for pair $j$ | $\lvert v_j\rvert/(f_j+r_j)$ | $-H\,\nabla_y v_j\cdot M_{:j}$ |

The example requires imbalance at most 0.1 and at least 10 local
relaxations on both grids at the finite optimum, profile points and
specified offsets. These scalar derivatives screen individual coordinates.
Coupled eigenmodes can behave differently. The code checks the undivided
inequality at each node, requires positive integrated traffic and excludes
one-way pairs. A separate short first step tests startup. If a transient
includes later switches, resolve those switches explicitly in `times(grid)`.

For an empty intermediate with constant loss coefficient $k$, a positive
input $v$ during the first backward Euler step gives $z=h(v-kz)$.
Its relative imbalance is $1/(1+2kh)$. A long step can conceal startup.
The extra step uses at most 0.05 divided by the largest sampled absolute
local decay rate when positive. The file
`benchmarks/verification/extent_reduction/Discovery.lean` proves the scalar
identity and the sampled integral bound. These proofs assume exact
arithmetic and do not certify floating-point solves or gaps between nodes.

The next check accelerates both rates of a reversible pair together
at fixed equilibrium constant, or shrinks one species storage coefficient
by factors of 2 and 10. Changes in readings and validation predictions
must stay within the stated budgets at the same fitted parameters.
These are conservative stress tests. A failed test does not prove
that no compensating fit exists.

Inspect `result.nominations` for every candidate, its metrics and vetoes.
Passing proposals enter the same joint DAE refits as manual choices.
PSSH removes storage from selected balances. QE imposes equal directional
rates while preserving the slow inventories. After each successful refit
the algorithm repeats the finite checks at the new fit and records
the selected rows in `trial.rechecked`. An empty result keeps all rates.

| Synthetic preparation | Decision on the same 256 and 512 step grids |
| --- | --- |
| Empty cell | Keep all finite rates. Startup imbalance reaches 92.6% for I and 94.3% for A ⇌ B. |
| A, B and I prepared consistently at the initial frequency | Use PSSH for I and QE for A ⇌ B. Shrinking B storage changes a validation reading by over six noise units. |

The prepared experiment starts at a known frequency of 1.4 per second
and ramps to the fitted value over 0.25 s. In the empty experiment the
fitted frequency applies from the start. Both use synthetic data.

### Fitting and manual proposals

`circx.fit_partitions` runs outside JIT and compiles the observation,
likelihood and derivatives for each fixed grid and partition. Enable
JAX float64. Supply the following arguments.

- `build(grid, species, reactions)` returns a differentiable function of
  the unconstrained fit coordinates. Empty index tuples select the full
  mechanism. For `chemical_dae`, pass the tuples as `pssh_species` and
  `equilibrium_reactions`. Only nominate reversible columns and use
  consistent initial conditions.
- The function returns `circx.PartitionPrediction` with a matrix of predicted
  readings shaped like the data, a shared positive definite channel
  covariance, cumulative net extents, a second matrix of validation
  predictions and a scalar Boolean success flag. Rows are independent.
  Use common physical times, input histories, channel order and extent
  units across grids. Include the solver and physical balance checks in
  the flag. For a QE flux, recover the net extent from the balances.
- Supply a starting vector, a differentiable vector of physical targets,
  and the fit-coordinate indices to profile. Optional `offsets` are vectors
  added to the finite optimum to test nearby parameters.
- Use `grids=[(1, 256), (1, 512)]` for a mixed cell, for example. For an
  axial problem use separate spatial and temporal comparisons such as
  `[(41, 512), (81, 256), (81, 512)]`. The final pair is the reference.
  A failing full fit or inadequate reference grid raises an error.
- Specify each `circx.ReductionLimits` value for the experiment.

| Limit | Maximum allowed change |
| --- | --- |
| sensitivity | Relative change of the expected information factor in any parameter direction |
| readings, validation | Largest per-row distance after whitening with the reference covariance |
| extent | Absolute difference in cumulative net extent, in the supplied units |
| target | Absolute shift of a physical target in reference local standard errors |
| noise | Largest absolute relative change of the channel variance in any linear combination, relative to the reference. Defaults to the covariance limit |
| covariance | Entrywise target covariance change divided by the two reference standard deviations, for observed and expected information |
| likelihood | Absolute change in twice the summed negative log likelihood |
| profile | Change in twice the conditional loss penalty at any reference anchor |

For reference and candidate sensitivity factors $A$ and $B$, the
sensitivity check computes the largest ratio
$\lVert(B-A)v\rVert_2/\lVert Av\rVert_2$ over nonzero directions $v$.
It includes derivatives of the fitted covariance. The reference must
have full stable column rank for this search. QE can preserve an
equilibrium ratio while eliminating sensitivity to the exchange speed.

The search tests PSSH first, in index order for automatic discovery or in supplied order for manual proposals. A
failed preliminary screen skips the refit. Use `screen=False` to attempt
refits even for over-budget DAE trials. This leaves the kinetic checks in place.
Each surviving trial starts from the latest accepted fit. Inspect
`result.trials` for its proposal, attempted refits, changes and failures.

Every grid and partition uses the same profile points. These fix one
coordinate at the finest full optimum plus or minus 1.96 local standard
errors and refit the others. Automatic discovery also checks both interior
points at one local standard error. These checks do not give confidence limits. Both unrestricted and
conditional fits must pass the score and decrement checks on their free
coordinates. The solver rejects losses whose floating-point spacing times
64 reaches the smaller likelihood or profile budget. This guard catches
severe cancellation. It cannot bound all likelihood evaluation errors.

Each candidate faces three comparisons.

1. Compare it with the original finite model on each grid.
2. Compare its coarser results with its fine fit (`grid_`).
3. Compare its coarser results directly with the finest full fit
   (`combined_`). This catches grid and reduction errors that add up.

The last two comparisons check the signals at the reference parameters
and their supplied offsets, then compare refitted predictions, physical
targets, covariance, likelihood and profile penalties. The initial full
model must itself pass refinement. For manual proposals in the empty cell
(`run(automatic=False)`), the 128 and 256 step
fits disagree by 0.525 in profile penalty, exceeding the 0.5 limit. With
256 and 512 steps the intermediate PSSH and reversible QE pass together.
Changing the slower species to PSSH fails the signal and extent limits.

Check every required observable on its actual exposure windows. A
fast equilibrium can preserve late concentrations while changing early
transfer rates. Include those rates in the comparison if they matter.
A successful final state alone gives no accuracy guarantee between
samples. Refine the original and reduced trajectories at the same
physical times and compare derivatives as well as values.

Pass the selected index tuples to `chemical_dae`. Validation predictions
enter selection, so reserve separate data for an independent final test.
This greedy local search does not establish global identifiability or
coverage of intervals after selection.

### Repeated fits with one experiment

For a fixed, pure model and observation operator, stack independent datasets
and starting vectors along a new leading axis. With the example installed
and the checkout on the import path, run the following from its root.

```python
import numpy as np
import circx as cx
from examples.inverse_reduction import inputs

settings = inputs(automatic=True, prefill=True)
y = settings.pop("data")
x = settings.pop("initial")
fits = cx.fit_partitions(**settings, data=np.stack([y, y * [1.003, 1]]),
                         initial=np.stack([x, x]), batch=True, compiled=True)
```

Each fit starts from its own supplied vector and repeats the full finite fit,
screening, grid checks and candidate refits. Compilations are shared within
this call only. The returned tuple preserves the dataset order. A failure of
any full reference stops the batch. A failed candidate stays in the trial log.
Use a separate call for different times, channel layouts, calibration models,
target definitions, grid families or solver settings. Keep all callback
dependencies immutable for the entire call. Do not use stateful callbacks.

Both JAX optimizers support batches. The default hybrid uses an Optax
L-BFGS warm start followed by damped Newton. With `optimizer="newton"`
or the legacy `compiled=True` shorthand, the initial free-coordinate
Hessian must already be positive definite. Both methods count rejected
steps against the iteration limit. The host
rechecks stationarity, numerical rank and physical covariance. The compiled
covariance calculation provides an independent full-rank cross-check.
Speed probes at two and ten times the original scale run together. Candidate
selection and the final decisions remain on the host. Compilation can cost
more than it saves for a single fit. These checks apply to the supplied
experiments and sampled profiles only.

### Protecting physical target precision

Pass a callback as `precision=` to `fit_partitions` to veto a joint reduction
before it can become the next parent. For each physical target, let $W$ be
the required interval half-width, $F$ and $R$ the calibrated simultaneous
half-widths for the original and reduced fits, and $N$ a separate numerical
error bound. The available margin is

$$
B = W - \max(F,R) - N.
$$

CircX requires $B>0$ and $\max(|C|,|D|)\le B$. Supply $C$, the shift or a
bound on the shift at common parameters. CircX computes $D$ from the reduced
and original fine-grid targets after refitting. Both shifts must refer to
the same finite baseline. Charge independent additive errors separately
in $N$. Use `strict=True` to exclude equality. The comparison uses the exact
values of the supplied binary numbers. Both shifts and the remaining margin
are recorded in `trial.precision`. Failed evidence is recorded in
`trial.failures` and the previous accepted partition is retained.

For example, suppose a single log-rate target has an independently established
precision requirement of 0.5 decades. The following illustrative bounds leave
0.125 decades for each shift.

```python
def precision(data, reference, fits, species, reactions):
    return cx.PrecisionBudget(
        requested=[0.5], full_half=[0.25], reduced_half=[0.3125],
        numerical=[0.0625], common=[0.10], estimable=[True],
        calibrated=True, simultaneous=True, strict=True,
    )
```

Use one entry per target in the order returned by `targets`. The callback
receives the current observation matrix, original and proposed fits in grid
order, and both proposed index tuples. Compute bounds for the actual data,
design and joint proposal, including nuisance parameters and any model
selection effects. Return `None` when evidence is unavailable. The flags are
caller attestations. CircX cannot establish simultaneous coverage from a
local Hessian alone. Omitting the callback leaves the ordinary comparison
limits in force without a physical precision claim.

## Additional inverse methods

- [Hybrid Optax and Newton fits](hybrid.md) explains the default warm start and differentiation of a stationary solution.
- [Spatial discovery](spatial_discovery.md) checks a proposed constraint in every reactor cell.
- [Simultaneous precision](precision_provider.md) computes statistical widths for calibrated affine Gaussian fits.
- [Exact lumping](lumping.md) combines indistinguishable species in closed first-order networks.

## Nonlinear uncertainty bounds

Use `nonlinear_uncertainty` on the host when you have calibrated marginal
Gaussian standard deviations and can bound the full model over parameter
boxes. For example, take a nonnegative concentration measured in two
channels. The instrument reports the concentration and its square.
All quantities below use the instrument's calibrated units.

```python
import numpy as np
import circx as cx

def enclose(lo, hi):
    left = np.array([lo[0], lo[0]**2])
    right = np.array([hi[0], hi[0]**2])
    return np.nextafter(left, -np.inf), np.nextafter(right, np.inf)

region = cx.nonlinear_uncertainty(
    [1., 1.], [0.01, 0.02], [0.], [2.], [enclose],
    calibrated=True, atol=[0.001], alpha=0.05,
)
print(region.lower, region.upper)
```

Here each channel is monotone over the entire domain. For a general
model, corners alone can miss interior extrema. Each callback must enclose
every prediction, including rounding, throughout every box it receives.
Include all nuisance coordinates and all plausible full models or grids.
The domain must cover the true parameters. Supply `observation_error`
for additional bounded observation bias and numerical error. A finite
number of grid comparisons alone does not establish such a bound.

The calculation uses a simultaneous Gaussian tail bound, allowing correlated
readings. For a fixed experiment under the stated assumptions, the probability
of reporting bounds that exclude a true coordinate is at most `alpha`.
The result includes unresolved terminal boxes at the requested coordinate
resolution `atol`. Search-bound contact, a missing interior witness or
an exhausted subdivision budget raises `ValueError`. The cost can grow
rapidly with dimension. The caller must justify calibration and the
enclosures. This calculation cannot establish uniqueness of a rate vector.

For selection use `region.provider(indices, widths, common=shift,
numerical=reserve)` as the `precision` argument of `fit_partitions`.
Supply indices in physical target order and requested half-widths and
numerical allowances in those units. The callback
`shift(data, reference, fits, species, reactions)` returns the common-parameter
target shifts or bounds. Use the same readings and target definitions.
The provider measures both fitted centers against the same outer bounds.
Selection still requires the other fit and sensitivity checks.
