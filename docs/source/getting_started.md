# Start with a dynamical system

circx stands for **Coupled Integration, Reduction, and Constraints in JAX**.
The general numerical layer works with states, equations, parameters and
admissibility conditions. A chemical mechanism is one way to build those
equations. Species, reaction rates and surface coverages are not requirements
of the general callback interface.

## A usable interface today

The opt-in `finite_rate_integrate` function accepts an ordinary differential
equation through two callbacks:

```python
from circx.core.integration.finite_rate import finite_rate_integrate

result = finite_rate_integrate(
    rhs, admissible, times, initial_state, parameters,
    newton_iters=12, root_atol=1e-10, root_rtol=1e-8,
)
```

| Input | Contract |
|---|---|
| `rhs(t, state, parameters)` | Pure JAX function returning the same flat floating-vector shape and dtype as `state` |
| `admissible(t, state, parameters)` | One Boolean. Declare the model's valid domain. Negative states are allowed when meaningful. |
| `times` | A strictly increasing time grid. Every adjacent pair is a backward-Euler step. |
| `initial_state` | Nonempty flat real floating vector at the first grid time |
| `parameters` | Real array PyTree, including nested dictionaries and tuples |

This method is first-order backward Euler. Its root tolerances control the
implicit equations, not the error of the time trajectory. Refine the grid to
assess time discretization. For the validated float64 examples, enable
`jax_enable_x64` before constructing arrays.

Check `result.success` and `result.step_success` before using `result.states`.
The result preserves an accepted prefix and marks a failed endpoint and its
unattempted suffix with NaNs. Differentiation of a failed solve is not valid.

Start with the [mechanical oscillator](examples/oscillator.md), which has no
chemistry, or the [gas-only reactor](examples/gas_phase.md). Both use this same
callback integration path.

## Which interface is which?

The existing top-level `circx.solve` is a specialized surface-PSSH PFR entry
point. It is not the general callback function above. Some general numerical
primitives and benchmark drivers live elsewhere in the package or repository.
The [implementation map](implementation.md) gives their scope.

The [public Python interface](interface.md) accepts `ODEProblem` and
`DAEProblem` through `simulate`. The latter solves regular semi-explicit
index-one systems with consistent initial conditions. Both use fixed-grid
`BackwardEuler`.
