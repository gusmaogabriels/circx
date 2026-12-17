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
