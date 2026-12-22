<p align="center">
  <img src="docs/source/_static/circx-logo.png" width="280" alt="circx"><br>
  <strong>Coupled Integration, Reduction, and Constraints in JAX</strong>
</p>

circx integrates stiff ordinary differential equations (ODEs) and regular
index-one differential-algebraic equations (DAEs) in JAX. It also provides
a constrained plug-flow reactor solver and explicit reactor models.

Read the [circx manual](https://github.com/gusmaogabriels/circx/tree/v0.2.3/docs/source) or [solve your first ODE](https://github.com/gusmaogabriels/circx/blob/v0.2.3/docs/source/getting_started.md).

Install the package and CLI in a Python 3.11 or newer environment.

```sh
python -m pip install circx==0.2.3
circx --help
circx capabilities
```

Download the oscillator input into a fresh directory, then validate and run it.

```sh
curl -fsSLO https://raw.githubusercontent.com/gusmaogabriels/circx/v0.2.3/examples/inputs/oscillator.json
circx validate oscillator.json
circx simulate oscillator.json --output results/oscillator
```

The simulation writes its input, summary and trajectory to `results/oscillator`.
Agents can get example inputs and local CLI commands from the public
[circx MCP service](https://gusmaogabriels.github.io/circx/mcp/).
You can also run a model from Python.

```python
import jax
import jax.numpy as jnp
import circx as crx

jax.config.update('jax_enable_x64', True)
problem = crx.ODEProblem(rhs=lambda t, y, p: -p*y, initial=jnp.array([1.]))
result = crx.simulate(problem, jnp.array(0.7), grid=jnp.linspace(0., 2., 101))
assert result.success
```

Use `DAEProblem` for a differential state coupled to regular algebraic constraints.
The general interface uses fixed-grid backward Euler. Root tolerance
does not replace time refinement. The original `circx.solve` PSSH PFR entry
point is retained. A chemical mechanism is not required by `ODEProblem`.

## Repository layout

| Directory | Contents |
|---|---|
| [src/circx/](src/circx/) | Installable Python package. [core/](src/circx/core/) contains numerical integration and solvers. [mkm/](src/circx/mkm/) contains microkinetic models, reactors and inverse methods. |
| [examples/](examples/) | Runnable models, a [synthetic TCAT axial fit](examples/tcat/README.md), JSON inputs and [versioned paper references](examples/validation/README.md). |
| [benchmarks/](benchmarks/) | [Solver comparisons](benchmarks/release/README.md), the [Harrick replay](benchmarks/harrick_isotope_switch/README.md), reference results and [Lean proofs](benchmarks/verification/extent_reduction/). |
| [tests/](tests/) | Automated checks for the Python interfaces, numerical methods and scientific regressions. |
| [docs/source/](docs/source/index.md) | User manual, mathematical formulation and worked examples. |
| [scripts/](scripts/) | Checks for the installed wheel and source distribution. |
| [requirements/](requirements/) | Dependency versions used in release validation. |
| [.github/workflows/](.github/workflows/) | Build, test and documentation workflows. |

See [the interface guide](docs/source/interface.md) and
[numerical verification](docs/source/verification.md).

## Data and citation

The reactor examples compare computed flows, surface coverages and isotope
signals with numerical references for specified inputs. The
[benchmark guide](examples/validation/README.md) gives the conditions and
checksums for each case. The [paper reference checks](docs/source/agents.md#verify-paper-references)
cover the 17 campaign files and the Harrick regression tests.
A separate [thermochemistry example](examples/thermochemistry/README.md)
shows how to calculate a heat capacity from tabulated coefficients.
The [data notice](DATA-SOURCES.md) identifies the datasets and their sources.

For publications using circx, cite the version used in the calculation.
The [software citation](CITATION.cff) gives the authors, title and release link.

### Adaptive calculations

The [adaptive solver guide](docs/source/adaptive.md) covers reaction extents,
time and mesh refinement, scaling, conservative transport and chemical
partition selection. Run `python examples/adaptive.py` for an analytic
extent and sensitivity check.
