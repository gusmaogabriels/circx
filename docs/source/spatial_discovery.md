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
