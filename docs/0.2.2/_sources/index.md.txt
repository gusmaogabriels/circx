# circx

**Coupled Integration, Reduction, and Constraints in JAX**

circx integrates ordinary differential equations and regular, semi-explicit
index-one differential-algebraic equations. It also provides structural
reductions, sensitivities, and specialized reactor models.

**[Solve your first ODE](getting_started.md)** to install circx from PyPI,
run a model in Python, and compare its trajectory endpoint with an exact solution.

## Work with a model

- [Python interface](interface.md) for defining equations, setting constraints, and inspecting solver results.
- [Command-line and agent guide](agents.md) for validating a JSON model, running a simulation locally, and finding the output files.
- [Mechanical oscillator](examples/oscillator.md) and [gas-phase reactor](examples/gas_phase.md) for worked examples with independent checks.

## Understand the calculations

- [Problem families](problems.md) and [structural methods](structure.md) for the mathematical assumptions.
- [Reactor formulation](formulation.md) and [gas and surface coupling](coupling.md) for how rates enter reactor balances.
- [Implementation map](implementation.md) and [verification](verification.md) for supported numerical paths and their validation evidence.

```{toctree}
:hidden:
:maxdepth: 1
:caption: Start here

getting_started
examples/oscillator
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Numerical concepts

problems
structure
scaling
adaptive
axial_options
measurements
hybrid
spatial_discovery
precision_provider
lumping
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Kinetics and reactor applications

formulation
stoichiometry
reactors
transport
examples/outlet_sensitivity
coupling
subspaces
numerics
examples/gas_phase
examples/extent-proofs
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Interfaces, validation and reference

interface
agents
verification
implementation
notation
documentation
```
