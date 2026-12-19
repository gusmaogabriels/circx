# Outlet sensitivity at a sharp front

How much does the last advective face matter when differentiating an outlet
signal? In this synthetic adsorption pulse, changing the outlet treatment
with a MUSCL interior reduced the relative sensitivity error from **4.26%
to 1.62%** at 321 nodes and 0.5 ms. Using WENO-Z in the interior reduced
it further to **1.25%**. The ranking reversed at 1,281 nodes and 0.0625 ms.

## Reproduce the comparison

{download}`Download outlet_sensitivity.py <../../../benchmarks/verification/adaptive/outlet_sensitivity.py>`
or use `benchmarks/verification/adaptive/outlet_sensitivity.py` from the
repository. In a fresh Python 3.12 environment, run the following from
the directory containing the script.

```sh
python -m pip install "circx==0.2.2" "jax==0.8.2" "jaxlib==0.8.2" "numpy==2.4.6"
python -m pip check
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
python outlet_sensitivity.py --output build/focus
python outlet_sensitivity.py --full --output build/full
```

The default run produces seven pulse comparisons.
The full run includes these seven, the same seven on a second waveform and
50 additional pulse comparisons. Use a new output directory for each run.
The script generates the inputs, compiles the solves with JAX and writes
`results.csv` plus one `.npz` file per case and reference. Each trace
contains `time_ms`, `outlet` and `sensitivity`. The filename ends in the
node count and the number of steps per millisecond. Each reference file
also includes `fd_1281`, a finite-difference estimate of the derivative.

## What changes at the outlet?

All rows below use 321 nodes, including the inlet, and the same 0.5 ms
time step. Each entry is a relative error in percent over 2,000 outlet
readings. Smaller values mean closer agreement with the reference.

| Scheme or control | Pulse gas | Pulse sensitivity | Switch gas | Switch sensitivity |
|---|---:|---:|---:|---:|
| `smooth_muscl` | 0.8882 | 4.2590 | 0.9653 | 2.0963 |
| `muscl_outlet_oldface` | 0.8882 | 4.2590 | 0.9653 | 2.0963 |
| `oweno3` | 0.1417 | 1.4151 | 0.2472 | 0.7541 |
| `smooth_koren` | 0.1412 | 1.4202 | 0.2472 | 0.7469 |
| `muscl_outlet` | 0.1981 | 1.6219 | 0.4071 | 0.7615 |
| `weno5z_oldface` | 0.9552 | 4.9018 | 1.0782 | 2.3929 |
| `weno5z` | 0.1321 | 1.2509 | 0.2601 | 0.7034 |

The compact options share the same outlet. At 321 nodes, WENO5-Z has
the smallest sensitivity errors among these reconstructions. At 1,281
nodes and 0.03125 ms, the pulse sensitivity errors are 0.2311% for
OWENO3, 0.2306% for smoothed Koren and 0.2392% for WENO5-Z. Smooth
MUSCL with the original outlet reaches 0.1029% at that resolution.
The ranking depends on the grid, time step and observable.

The two `_oldface` rows are experimental controls available only in the
script. They replace the advective flux on both terminal faces by the
penultimate donor flux at each RK2 stage. The interior reconstruction,
dispersion, chemistry and forcing stay fixed. The two equal face changes
cancel in the outlet half-cell and change the balance in the penultimate
cell. Dispersion couples that cell to the outlet.

This diagnostic uses a private stage function in 0.2.2. It stops if any
flux correction factor differs from one, checks the modified states and
verifies that the MUSCL donor control matches `smooth_muscl` to within
$10^{-10}$ absolute error in both traces. The paired WENO-Z comparison
shows why an interior-only explanation fails here. With the donor exit,
WENO-Z gives a larger sensitivity error than smooth MUSCL for both inputs.

## Change the grid and time step separately

These are pulse sensitivity errors in percent. Compare rows at fixed time
step to isolate spatial refinement, then hold the node count fixed and
halve the time step. The time step is the duration of a complete split step.

| Nodes | Step (ms) | `smooth_muscl` | `muscl_outlet` | `weno5z` |
|---:|---:|---:|---:|---:|
| 161 | 1 | 19.3859 | 10.1888 | 10.6287 |
| 321 | 1 | 4.8395 | 2.1020 | 1.8746 |
| 321 | 0.5 | 4.2590 | 1.6219 | 1.2509 |
| 321 | 0.25 | 3.9662 | 1.4507 | 0.9568 |
| 321 | 0.125 | 3.8196 | 1.3911 | 0.8221 |
| 641 | 0.25 | 0.8492 | 0.7402 | 0.4919 |
| 641 | 0.125 | 0.6906 | 0.7646 | 0.4995 |
| 641 | 0.0625 | 0.6127 | 0.7919 | 0.5258 |
| 1281 | 0.125 | 0.2278 | 0.2763 | 0.2168 |
| 1281 | 0.0625 | 0.1440 | 0.2898 | 0.2236 |
| 1281 | 0.03125 | 0.1029 | 0.3060 | 0.2392 |

At 1,281 nodes, halving the step from 0.125 to 0.0625 ms changes which
scheme has the smallest error. Errors from space, time and boundary
treatment can partially cancel. For a fit, repeat both refinements on the
observable and parameter direction of interest before choosing a scheme.

## Model and error measures

Let $z$ be position divided by bed length, $t$ time in seconds, $y$ the gas
mole fraction and $\theta$ the occupied site fraction. The common log rate
multiplier $q$ changes both kinetic rates while keeping their ratio fixed.
The equations on $0\le z\le 1$ are

$$
\begin{aligned}
\partial_t\theta &= e^q[256y(1-\theta)-16\theta],\\
\partial_t y &= \tfrac{1}{400}\partial_{zz} y
  -\partial_z\left(\frac{0.9375\,y}{1-y}\right)
  -0.02\,\partial_t\theta .
\end{aligned}
$$

Initially $y=1/16$ and $\theta=1/2$ everywhere. The inlet prescribes
$y(0,t)$ by linear interpolation between the knots below. The exit has
$\partial_z y(1,t)=0$. The second gas column in the script stays zero.

| Waveform | Knot times (ms) | Inlet values multiplied by 16 |
|---|---|---|
| Pulse | 0, 64, 68, 320, 324, 2000 | 1, 1, 3, 3, 1, 1 |
| Switch | 0, 120, 128, 270, 278, 480, 488, 600, 608, 2000 | 1, 1, 0.25, 0.25, 1, 1, 2, 2, 1, 1 |

Sample $Y_i=y(1,i/1000)$ at $q=0$ for $i=1,\ldots,2000$.
A JAX Jacobian-vector product gives $S_i=\partial_q Y_i$ at the same
times. With reference traces $Y_r,S_r$, the two percentage errors are

$$
E_Y=100\frac{\lVert Y-Y_r\rVert_2}{\lVert Y_r-1/16\rVert_2},
\qquad
E_S=100\frac{\lVert S-S_r\rVert_2}{\lVert S_r\rVert_2}.
$$

The five public schemes use `circx.replay_transport` once per half-step
with one fixed RK2 substep and the same midpoint feed. Between halves the
script solves the local backward Euler equation by taking the smaller
quadratic root, conserving $y+0.02\theta$. Each step checks transport
success, admissibility, the chemical residual and the change in inventory
against boundary transfers. The outlet has half weight. The `max_defect`
column reports the largest absolute chemical or inventory residual in
these normalized units. The run stops above $10^{-10}$.

## Reference and derivative checks

The reference advances both equations together by classical RK4. It uses
fourth-order centered spatial differences, a polynomial extension at the
inlet and a zero-slope polynomial extension at the exit. It shares no
CircX transport or reaction step. For the pulse, refining the reference
from 1,281 nodes at 0.03125 ms to 2,561 nodes at 0.015625 ms changed the
gas and sensitivity traces by 0.00049% and 0.00219%, respectively. The
table uses the finer pulse reference. The switch uses the 1,281-node
reference and has no second reference grid in this test.

For both inputs the script compares the 1,281-node reference derivative
with a five-point centered difference from four primal solves at
$q=\pm0.002,\pm0.004$. It also checks each public scheme at 321 nodes
and 0.5 ms against its own centered difference at $q=\pm10^{-5}$. The
respective discrepancy limits are 0.0001% and 0.001%. These tests check
differentiation of the discrete solves. The table measures agreement
across different discretizations. On the reported CPU run the largest
discrete derivative discrepancy among the ten public scheme checks
was below 0.000012 percent, even though the pulse error against
the reference reached 4.26% on that grid.

## Scope and further methods

This case tests a single reversible rate pair and one parameter direction
with instantaneous synthetic readings. It gives no estimate of experimental
uncertainty, identifiability, runtime advantage or full reactor fit quality.
A limiter can change branches during a perturbation. Fifth-order WENO-Z
reconstruction in a smooth interior gives no fifth-order guarantee for
the split solution or its derivative. See the [transport options](../adaptive.md#experimental-higher-order-axial-transport)
for the stencil, citations and boundary restrictions.

The following research directions are outside the five schemes tested here.

- For changing inlet conditions, [Cavallazzi, Pérez Cuadrado and Pinelli (2026 preprint)](https://arxiv.org/abs/2604.09183)
  design boundary stencils for specific Runge–Kutta stages. They test
  third-order time stepping for advection. Here, one could vary the inlet
  treatment while holding the outlet fixed to isolate its effect on $S$.
- For outlet accuracy, [Worku and Zingg](https://doi.org/10.1007/s10915-021-01707-5)
  analyze adjoint consistency and output accuracy for steady diffusion, and
  [Linders, Carpenter and Nordström (2024)](https://doi.org/10.1016/j.jcp.2024.112794)
  test adaptive summation-by-parts stencils on linear advection.
  A coupled comparison would need to check both $Y$ and $S$.
- For stiff steps, a [2025 implicit discontinuous Galerkin study](https://doi.org/10.1016/j.apnum.2025.01.006)
  enforces bounds on cell averages and then point values for a scalar
  convection–diffusion–reaction equation. The [Fanizza and Renac preprint (2026)](https://arxiv.org/abs/2605.08038)
  limits corrections to an admissible low-order solution for hyperbolic
  systems. Applying either approach here would require separate checks of
  the coupled gas, carrier and surface inventories and their derivatives.
