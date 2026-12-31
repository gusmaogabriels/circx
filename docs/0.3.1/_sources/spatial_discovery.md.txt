# One reduction across several reactor cells

Use `circx.SpatialDiscovery` when the same chemistry acts in every cell of a
small spatial model. The experiment can observe only the outlet. The kinetic
screen still checks each cell. For example, an intermediate can be steady at
the outlet while it accumulates near the inlet. In that case the screen
retains storage for the intermediate throughout the reactor.

## Define the experiment

Use a grid pair `(cells, steps)`. Pass a **local** stoichiometric matrix with
one row per species and one column per reaction. With $c$ cells the coupled
matrix is $I_c\otimes S$. The solver retains transport in the differential
and algebraic balances. Define the following pure callbacks.

| Callback | Contract |
|---|---|
| `initial(grid)` | Finite float64 array of shape (cells, species), consistent with the initial constraints |
| `times(grid)` | Physical time nodes including both endpoints and any switches |
| `directional_rates(t, Y, q)` | Two nonnegative arrays of shape (cells, reactions) in local reaction order |
| `transport(t, Y, q)` | Source array matching the shape of `Y`, including inlet, outlet and cell-volume factors |
| `admissible(t, Y, q)` | One Boolean covering the entire state |
| `observe(grid, times, history, q, species, reactions)` | A `PartitionPrediction` with the same observation times, units and extent basis across grids |

Here `Y` has shape (cells, species) and `history` adds a leading time axis.
Use local indices for both tuples supplied to `observe`. The user defines
fluxes and boundary conditions. To compare total amounts across grids,
weight the local concentrations by their cell volumes. Reconstruct the net
equilibrium extent from the balance, including transport.

## Run a balanced exchange control

This synthetic example uses two equal volumes that exchange material. Each
cell contains the same reversible pair A ⇌ B. The fitted coordinate is
detector gain. Only B is observed.

```python
import jax
import jax.numpy as jnp
import numpy as np
import circx as cx

jax.config.update("jax_enable_x64", True)

def observe(grid, times, history, q, species, reactions):
    b = history[:: grid[1] // 2, :, 1].mean(axis=1, keepdims=True)
    signal = q[0] * b
    return cx.PartitionPrediction(
        signal[1:2], jnp.eye(1), b - b[0], signal[-1:], True
    )

model = cx.SpatialDiscovery(
    stoichiometry=[[-1.0], [1.0]],
    directional_rates=lambda t, y, q: (7 * y[:, :1], 7 * y[:, 1:]),
    initial=lambda grid: np.ones((grid[0], 2)),
    times=lambda grid: np.linspace(0, 1, grid[1] + 1),
    method=cx.BackwardEuler(),
    observe=observe,
    horizon=1.0,
    balance_fraction=0.1,
    min_relaxations=10.0,
    transport=lambda t, y, q: y[::-1] - y,
)
result = cx.fit_partitions(
    model, [[1.5]], [1.0], lambda q: q,
    grids=[(1, 4), (2, 2), (2, 4)],
    profiles=[0], compiled=True,
    limits=cx.ReductionLimits(
        sensitivity=0.1, readings=0.1, extent=0.1, target=0.1,
        covariance=0.1, likelihood=1.0, profile=1.0, validation=0.1,
    ),
)
assert result.equilibrium_reactions == (0,)
```

In this control the equilibrium fraction is one half at every node.
The pair relaxes 14 times in one second. The local storage tests give at
most eight relaxations. The illustrative cutoff of ten therefore screens
out both PSSH proposals. The exchange speed is fixed in this experiment.
Fitting that speed would require information beyond the balanced trace.

## What the decision covers

For each grid, the screen integrates activity in each cell separately.
Every cell needs positive activity, adequate local relaxation and an
acceptable imbalance including startup. Reversible candidates need both
directions active in every cell. Speed probes perturb all cells together.
A passing candidate must still pass [joint refitting, independent grid checks
and the requested precision checks](measurements.md). The returned species
and reaction indices apply to all cells. Replay the accepted model using
`model(grid, result.pssh_species, result.equilibrium_reactions)(q)`.

The local relaxation tests include transport in the storage derivative.
They cannot certify every collective transport mode. This implementation
uses dense coupled matrices and fixed-grid backward Euler. It targets small
systems with a shared partition. The solver and fixed-partition predictions
support JAX differentiation on regular branches. Selection is discrete.

## Require evidence from a reactor experiment

Pass `axial_check=check` to `fit_partitions` to add a decision after a
successful joint refit. The function receives `(data, grids, reference, trial)`.
The arrays are copies. `reference` contains the original finite fits and
`trial.fits` contains the joint fits, both in grid order. Compare the same
physical outlet, inlet, detector times and exposure windows in every model.
Keep the calibration, target definition and budgets fixed during selection.

Return a `circx.AxialEvidence` with one pair per check. Each pair contains
the worst nonnegative error and its inclusive upper bound, in the same units.
This is equivalent to testing an error divided by a positive budget against
one. A zero bound requires exact zero. Encode a strict predicate with
`(0, 0)` for success or `(1, 0)` for failure. Use `None` when a test or a
justified threshold is missing. For example, with no noise calibration,
`precision=None` leaves the decision unresolved. A failed check takes
precedence and all missing fields remain visible.

| Fields | Evidence to supply |
| --- | --- |
| `residual`, `domain`, `attraction` | Check the original constrained equations, every accepted stage, initial consistency and decay of the eliminated directions. A small residual can occur on a repelling branch. |
| `inventory`, `storage` | Close the balance with the inlet and outlet fluxes. Bound the storage discarded by PSSH separately. Preserve slow inventory under QE. |
| `spatial`, `temporal` | Change one axis at a time. Include fixed-parameter replays and compare refitted targets under refinement. |
| `derivative`, `stationarity` | Test every protected direction independently, including feasible one-sided perturbations at zero. Use stationarity appropriate to the optimizer and bounds. |
| `common`, `refit` | Compare at common physical parameters and after fitting each model separately to the training observations. |
| `rank`, `precision` | Check estimability and uncertainty of the chosen physical targets including nuisance parameters. Account for calibration, numerical uncertainty and selection. |
| `prediction` | Compare the prespecified validation signal. Keep any final blind data out of the selection loop. |

The callback runs only when the built-in comparison succeeds. A failed or
unresolved check retains the previous parent. Invalid evidence or a verifier
exception aborts the search. Examine `result.trials[i].axial`, its
`violations` and `missing` fields and the trial's `failures`. A value of
`None` for `trial.axial` means the callback did not run. Keeping the finite
model as a fallback conveys no experimental approval. The caller supplies
the evidence and remains responsible for its provenance and scope.

### Audit early rejections

Use `early_checks=()` to refit all viable proposals, including those
that already exceeded a common-parameter limit. By default all five
checks can rule out a refit. Supply a subset of `noise`, `readings`,
`validation`, `extent` and `sensitivity` to control which checks can
stop a trial early. The final decision still applies every limit.
