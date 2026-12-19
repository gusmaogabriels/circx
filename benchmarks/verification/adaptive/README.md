# Checking adaptive CIRCX calculations

These controls separate conservation, chemistry feasibility, spatial accuracy,
time accuracy, and differentiation. They use CPU JAX and double precision
except for explicit single precision controls. Keep the numerical cache outside
the repository.

## Analytic and stress checks

Run from the repository root with the test dependencies. Include the root
and the installed package on the Python path. For a source checkout, include
`src` as well.

```sh
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
export PYTHONPATH="src:.${PYTHONPATH:+:$PYTHONPATH}"
b=benchmarks/verification/adaptive
python "$b/oracles.py"
python "$b/reduction.py"
python "$b/transport_sweep.py"
```

The batch control checks both directional extents and both rate sensitivities
against the closed solution of reversible first-order exchange. It checks a
change of units, the stoichiometric balance and agreement between forward
and reverse differentiation on the grid chosen by the pilot. The periodic
control translates and damps two Fourier modes with distinct diffusivities.
Estimate order from successive errors against the exact solution. Smooth
periodic order need not persist at a switch, a limiter transition or an
outlet. The reduction control compares a joint quasi-equilibrium and quasi-steady-state choice with exact finite-rate and reduced histories on three grids. The random sweep checks carrier slack, positivity and integrated
balance on periodic and open grids.

## Outlet sensitivity in 0.2.1

Run [outlet_sensitivity.py](outlet_sensitivity.py) in a clean environment
with the installed 0.2.1 package. The [benchmark guide](../../../docs/source/examples/outlet_sensitivity.md)
gives the exact commands, reference equations, outlet controls and grid sweep.
This standalone example generates its own inputs and uses no TCAT packages.

## Coupled bed

Use the [TCAT example dependencies](../../../examples/tcat/) and the same
environment as above. Choose a fresh output directory for each run. The
commands below reproduce the comparison set. These runs include expensive
fine-grid solves.

```sh
f=$(mktemp -d)/fields
python "$b/bed_refinement.py" "$f"
python "$b/bed_refinement.py" "$f" --plans 81,8,128 161,8,128 321,8,128 161,16,64 321,16,64
python "$b/bed_refinement.py" "$f" --cases moderate-empty moderate-prefill --plans 81,32,4 81,64,2 81,128,1
python "$b/bed_refinement.py" "$f" --schemes upwind2 --cases moderate-empty --plans 161,32,32 161,64,16 161,128,8 321,32,32 321,64,16 321,128,8 161,256,4 321,256,4
python "$b/compare_bed.py" "$f"
python "$b/stiffness.py"
```

Each triple gives the axial node count, the factor dividing 4 ms and
the minimum substep count per transport half-step. The half-step cap is
the reciprocal of that count. The adaptive guard may further subdivide.
Within each time series the maximum physical transport increment stays
fixed. The CO inlet rises linearly from 396 to 400 ms. Each calculation
returns to 200 common sample times through 796 ms. Compare matching nodes
downstream of the prescribed inlet. The last node represents a half cell.

The comparison writes `comparisons.csv` next to the fields directory.
CO, O2 and CO2 columns give maximum absolute outlet changes in ppm. The
field maximum includes all downstream nodes. Coverage is an absolute
site-fraction change. Slots 0 through 3 denote CO*, O2*, O* and CO2*.
The main comparisons cover two kinetic vectors with empty and oxygen-filled
initial gas. The finest time controls focus on the moderate vector. The
local checks target limited upwind2 in the initially empty moderate case.
Always compare the specific observable used for fitting. Rows labeled `vs MUSCL` compare
the two schemes on the identical grid. The report checks that the maximum
outlet change decreases along each primary refinement sequence. It does
not assume monotonic change in local coverage or set a universal tolerance.

The stiffness sweep accelerates both directions of four pairs together,
keeps their equilibrium ratios and K3 fixed, and retries the same forcing
on successively shorter coupled steps. It reports the first failing
sample and stage, or the first feasible step. A feasible solution still
needs mesh and time studies before use in a fit. Exhausting this search
leaves the kinetics unresolved.

## Compare instrument records and refitted targets

Run the small two-path example independently of TCAT. It fits both rates
and two offsets. It also checks a target that becomes unidentifiable when
only the sum of the products is measured.

```sh
python -m examples.instrument_fit
```

For the bed study, use the same fields directory and the adjacent
`comparisons.csv` from the coupled-bed commands. All schedules, gains and
standard deviations here are synthetic.

```sh
python "$b/instrument_bed.py" "$f" "$f/../readings.csv"
```

This computes 600 comparisons on 148 trajectories. It samples outlet O₂
instantaneously and over 8 ms every 20 ms with an assumed 50 ppm standard
deviation. Local CO₂* coverage uses 40 ms exposures every 80 ms with an
assumed standard deviation of 0.001 in absolute site fraction. The 1 mm
probe is common to every grid. The 0.125 mm probe uses only grids that have
that node. The exposure averages integrate a linear interpolant through
stored samples 4 ms apart. A separate trapezoid calculation checks each
average. Shorter unresolved features require denser output.

For the initially empty moderate case, the following optional calculations
extend limited upwind2 to 1,281 nodes and independently refine the coupled
step at 321 nodes. The long schedules can take several minutes. Set the
TCAT adapter's `transport_budget` high enough for the requested step cap
and any retries. The default is 256 attempts per half-step. The script
reserves at least twice the nominal substep count.

```sh
extra=$(mktemp -d)
python "$b/bed_refinement.py" "$extra" --schemes upwind2 --cases moderate-empty --plans 321,512,2 321,16,160 641,16,160 321,16,640 641,16,640 1281,16,640
python "$b/instrument_bed.py" "$f" "$f/../extended.csv" --extra "$extra"
```

The spatial pilot holds the coupled step at 0.25 ms and uses 640 transport
substeps per half. The time pilot starts at 0.25 ms and holds the maximum
physical transport step fixed at 1.953125 microseconds. Each pilot requires
two consecutive joint distances at most 0.25 on a fixed schedule. These
tests address separate axes. Qualifying a single production grid requires
checking both directions at the intended resolution and over the fitting
range. Each CSV row reports the maximum native-unit change, its acquisition
start, the norm of the raw changes and the joint distance after scaling.

The reduction control also compares ten 50 ms exposure averages of D
against the exact change from replacing two differential equations with
algebraic conditions. Its measurement check is an independent veto after
the state-level partition test. A more precise detector can reveal the
reduction error even when both calculations meet the same state tolerance.

## Separate solver time and saved output time

```sh
python "$b/fit_spacing.py"
```

This nonlinear fit compares an 81-node prediction to synthetic 161-node data.
Both solve the initially empty moderate bed with limited upwind2, a 1 ms
coupled step and 64 transport substeps per half. The fit multiplies the
first pair of directional coefficients by the same positive factor to keep
their ratio constant. It estimates separate CO and CO₂ gains and offsets.
Only the fitting model is resampled. Every first, second or fourth stored
value is retained and linearly interpolated before the observation model.

The example integrates a 15 ms first-order detector response over trailing
10 ms exposures at intervals of 10 ms, offset by 2 ms for CO₂. There is no
transfer line model. Each standard deviation is set to 0.0003 times the
corresponding synthetic reference span. This intentionally gives very high
weight to trace CO₂. Replace these weights with measured uncertainty for an
actual experiment. The scalar optimization searches log multipliers between
−0.5 and 0.5. The check compares the local prediction with a nonlinear fit
and checks the objective on both sides of the optimum. It uses a denser
comparison grid without assuming exact spatial or temporal convergence.

## Inverse comparison on common observations

With the TCAT example dependencies installed, run
`python -m benchmarks.verification.adaptive.upwind_fit` from the repository
root. The benchmark fits one activation enthalpy on a shared, noiseless
CO and CO₂ record. Smooth MUSCL at 41 nodes and 1 ms supplies the record.
The tracer-derived inlet table is held fixed with linear interpolation,
and every model is scored at the same 99 times per channel. The objective
uses the channel ranges. Each line reports the largest discrepancy per
channel at the generating parameter (ppm), the refitted enthalpy, and
normalized RMS errors before and after refitting.

The benchmark first compares three schemes on the 11-node grid. It then
refines the mesh at 4 ms and the split step at 41 nodes. The reference
is a finite-grid calculation. Agreement on this experiment cannot
establish continuum convergence or resolve other kinetic parameters.
