# circx

**Coupled Integration, Reduction, and Constraints in JAX**

circx works with dynamical equations, algebraic constraints, structural
reductions and their derivatives. Chemical kinetics and reactor modeling form
an application layer. The general callback path does not require a chemical
mechanism or a surface phase.

Start with an ordinary differential equation and the
[non-chemical oscillator example](examples/oscillator.md). Then explore
[problem families](problems.md), [structural methods](structure.md) or the
[reaction–reactor formulation](formulation.md).

The [implementation map](implementation.md) and [validation scope](verification.md)
distinguish existing numerical paths from broader mathematical families. The
[public Python interface](interface.md) supports ODEs and regular semi-explicit
index-one DAEs. The [agent commands](agents.md) describe the registered JSON
models.

```{toctree}
:maxdepth: 1
:caption: Start here

getting_started
examples/oscillator
```

```{toctree}
:maxdepth: 1
:caption: Numerical concepts

problems
structure
scaling
```

```{toctree}
:maxdepth: 1
:caption: Kinetics and reactor applications

formulation
stoichiometry
reactors
transport
coupling
subspaces
numerics
examples/gas_phase
examples/extent-proofs
```

```{toctree}
:maxdepth: 1
:caption: Interfaces, validation and reference

interface
agents
verification
implementation
notation
documentation
```
