# Validation and release scope

Validation belongs to a particular operator, input state, method and software
revision. A successful component test does not qualify every driver that uses
that component.

## What to test for each supported path

| Layer | Required evidence |
|---|---|
| Input contract | Shapes, dtypes, units, consistent initialization and explicit unsupported-case errors |
| Dynamics | Complete saved trajectories against known solutions or independent, converged references |
| Constraints | Independent conservation/residual calculations and physical-domain checks |
| Discretization | Time refinement and, when applicable, spatial refinement |
| Differentiation | JVP/VJP and each advertised Hessian route against independent controls |
| Failure behavior | Invalid inputs, singular roots, failed iterations and exhausted budgets remain distinguishable |
| Packaging | Installed-package behavior, included data and a declared dependency matrix |

## Reproduce the release checks

The validation workflow builds the wheel from the source distribution, checks
the bundled data against its SHA-256 manifest and runs the installed package
on Linux and macOS. It exercises the Python interface and the installed CLI,
including invalid inputs and failed solves. Each run saves the test reports
and numerical comparisons as GitHub Actions artifacts.

From a checkout with the test dependencies installed, run

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m benchmarks.release.full_suite --output build/validation
```

## JAX compatibility

For repeatable release comparisons, keep the constraints in
`requirements/validation.txt`. They pin both JAX packages to 0.8.2.
Keep the wheel checksum, exact dependency versions, Python version, device
and precision settings with each scientific comparison.

To check compatibility with a newer JAX release, run the following
commands from the checkout root with Python 3.11 or 3.12 and a fresh
output directory. The script selects the latest stable JAX available
for that interpreter. Check the version against PyPI before reporting
compatibility with the latest release. A newer release may require a
different Python version.

```sh
python -m pip install build
python -m build
bash scripts/check_latest_jax.sh dist/*.whl qualification/latest-jax
```

Use a clean `dist/` directory containing one wheel. The script creates a
temporary environment and installs the selected JAX version with the
wheel. A dependency conflict fails the check. The full CPU float64 test
suite runs against the installed wheel. The output directory retains
`installed.txt`, the test inventory and per-module reports. A passing run
applies to those versions. The pinned release checks run independently.

## Reactor reference cases

The E1, E8, Harrick and RWGS cases record their input conventions and
checksums in `examples/validation/`. The forward checks compare observations
on their recorded grids.

RWGS site totals are part of the case definition. Current default totals of
one per pool differ from the historical convention. The fixed-checkpoint
control does not justify freezing a parameter-dependent capacity map during
an inverse fit. Refit and profile operators must remain distinct.

The 500 K E1 paper regression now advances the two saved parameter vectors
to 100 g with the opt-in steady-surface gas rates. The reference comparison
and the stored-fit audit answer different questions. The former checks the
forward operator, while the latter recomputes selected diagnostics at saved
parameter values.

The archived 750 K RWGS reference fixes the inlet capacities at approximately
0.364 and 0.636. The regenerated gas campaign uses 0.5 for each pool. Each
comparison must use its own capacities along with the same kinetic parameters
and catalyst loadings.

## Diffrax trajectory comparisons

The release work–precision sweep scores Diffrax Kvaerno5 forward trajectories
for stiff consecutive reactions, the semidiscrete heat equation, Robertson
kinetics and an analytically reduced Langmuir PFR. It compares saved states
with the case references. Parameter derivatives are outside this sweep.

## Transient catalytic PDE benchmark

A four-cell CO oxidation bed couples gas advection and dispersion to finite-rate
coverage balances. circx advances the 28-state system by backward Euler.
The comparator uses DiscOpt to transcribe those balances over the full time
grid and POUNCE to solve the resulting system. At 16, 32, 64 and
128 time steps, the release check compares every gas concentration and coverage,
the inlet and outlet atom flows, and the accumulated inventory. Independent
Radau and BDF runs define the continuous-time reference on this spatial grid.
At 32 steps, comparisons of the observed likelihood Hessian and the
Gauss–Newton matrix use the same 48 outlet observations and ten log rate
constants. The finest-grid acceptance limits are 5% relative trajectory error
for outlet CO₂ and 0.75% for the coverage block in the Euclidean norm on the
common sampling grid. Separate timings record warmed compiled calls and a
complete 16-step forward solve with JAX JIT disabled.

## Axial outlet sensitivity

The [adsorption pulse and switch benchmark](examples/outlet_sensitivity.md)
compares three axial schemes against an independent spatial and temporal
discretization. It checks the outlet trace and its derivative with respect
to a common log rate multiplier. Two controls isolate the effect of the last
two advective faces. The ranking changes with resolution.

## Analytical controls

The [gas-only controls](examples/gas_phase.md) compare complete batch and CSTR
histories with analytical solutions. The [oscillator controls](examples/oscillator.md)
check signed states, forward and reverse derivatives, and time refinement.

The non-MKM benchmark drivers include problem-specific Lotka–Volterra and Van
der Pol routines in `benchmarks/standard_dae/circx_standard.py`. Their tests do
not constitute validation of a single general public DAE interface. The Lotka
checks use invariant, period and amplitude observables. The Van der Pol check
uses a published endpoint reference and a declared 5% relative tolerance. These
are different metrics and should not be presented as full-trajectory accuracy
of arbitrary models.

## A scoped first release

Publish only the public methods and model combinations named in the release's
capability table. Test the actual cleaned artifact, its examples and its input
interface. Maintain independent numerical references and retain the settings
needed to reproduce each result. Unqualified methods remain experimental.
