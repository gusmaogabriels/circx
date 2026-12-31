# Implementation map

The general numerical layer accepts states and equations. Application adapters impose more specific contracts. A mathematical family in this manual is not a claim that every problem in that family has a qualified driver.

| Component | Source (from repository root) | Current contract |
|---|---|---|
| Generic ODE and index-one DAE callback integration | `src/circx/core/integration/finite_rate.py` | Pure JAX differential, optional algebraic and admissibility callbacks. Backward Euler on a supplied grid. No chemistry or surface assumption. |
| Mechanical oscillator example | `examples/damped_oscillator.py` | Signed displacement and velocity through the generic callback path. No chemical state layout. |
| Gas-only batch/CSTR example | `examples/gas_phase_reactors.py` | Reversible homogeneous A/B chemistry, optional CSTR dilution, no site states or spatial operators. |
| Legacy CSTR/PFR wrappers | `src/circx/mkm/reactors/base.py`, `src/circx/mkm/reactors/cstr.py`, `src/circx/mkm/reactors/pfr.py` | The base wrapper calls `pssh_xl` and carries a specialized gas/surface state layout. They are not generic gas-only adapters. |
| TCAT full finite-rate adapter | `src/circx/mkm/reactors/tcat_full.py` | Parsed TCAT gas/adsorbate mechanism and axial grid. Currently requires nonempty gas and adsorbate lists. |
| Spatial operators | `src/circx/mkm/reactors/tcat_transport.py` | FD/FE/FV callbacks for the TCAT finite-rate adapter. Transport is separate from local chemical production. |
| Structural bases | `src/circx/core/decomposition/svd.py` | Full and gas/surface block decomposition helpers. Inspect supported shapes and rank tolerance for the chosen entry point. |
| Constraint scaling | `src/circx/core/decomposition/eigen.py` | Structural projectors and row scaling. This is not, by itself, a kinetic fast/slow analysis. |
| Implicit roots | `src/circx/core/solvers/implicit_root.py` | Selected-root sensitivity rules. Regularity and derivative order must be qualified for the actual solver path. |

## Public boundary

`simulate` accepts `ODEProblem` and `DAEProblem` through the shared fixed-grid
implicit kernel. Both accept model callbacks directly. The registered JSON examples cover a
mechanical oscillator and gas-only batch/CSTR balances. General mechanism and
reactor builders remain future work. `circx.solve` retains the specialized
PSSH PFR contract. See the [public interface](interface.md).

`src/circx/core/csp_integrator.py` also contains an experimental generic autonomous
ODE routine. Its existence does not qualify a universal adaptive solve-and-gradient
path. Non-chemical benchmark routines under `benchmarks/standard_dae/` are
problem-specific and are not installed general solver APIs.

## Reaction-adapter contract

A reusable reactor layer should make the following choices explicit:

1. State layout and inventory units, with an empty surface block allowed when no surface exists.
2. Each reaction group's rate basis and the conversion into every participating phase balance.
3. Optional flow and optional spatial transport, each separable from reaction sources.
4. Optional algebraic constraints. Do not invoke PSSH merely because a model is chemical.
5. Initial and boundary data, temperature/pressure closure and admissibility rules.
6. Scope of primal, sensitivity and uncertainty validation.

The gas-only example exercises the existing general finite-rate callback interface. It does not silently relax the specialized TCAT or PSSH wrapper contracts. That would require additional model-specific validation.

