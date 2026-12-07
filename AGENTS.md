# Contributing to circx

Use `circx capabilities` and the [Python interface guide](docs/source/interface.md)
to select a solver. `circx.simulate` accepts `ODEProblem` and regular
semi-explicit index-one `DAEProblem` systems on a supplied grid. `circx.solve`
integrates constrained plug-flow reactors. For registered JSON models, use
`circx schema` and `circx validate INPUT.json` before simulation.
For repository discovery and CLI setup, follow the [agent guide](docs/source/agents.md).

Preserve state ordering, units, site capacities, observation coordinates and
differentiable parameter paths. For DAEs, supply consistent initial differential
and algebraic states. Check solver success and compare full trajectories on
common coordinates. Test conservation and algebraic residuals at the same
state. Refine the grid separately to measure time-discretization error.

Give each numerical change a reproducible case, its solver settings and an
analytic or independently converged reference. Exercise every derivative
order the change claims to support. For failures, record the first affected
sample, package versions and precision. `circx skill` prints the packaged
diagnostic instructions.

Follow the [contributor guide](CONTRIBUTING.md) to set up the test environment.
Run the affected tests and build the documentation with
`python -m sphinx -n -W --keep-going -b html docs/source build/docs`.
The validation workflow also tests the installed distribution on Linux and macOS.
