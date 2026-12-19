# CO oxidation in an axial bed with TCAT and circx

Fit one activation enthalpy to synthetic CO and CO₂ traces, then repeat the fit
with scaled equations. This checkout calls TCAT from Python.
It generates the tracer and observations locally. It contains no raw PSU data.
The strings `psu` and `psu-variable` select TCAT outlet and velocity conventions.

## Run from the repository root

Use Python 3.12 and Git. Installation uses PyPI and the five TCAT repositories
pinned in [requirements.txt](requirements.txt). After setup the runs are offline.
Leave Python assertions enabled.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r examples/tcat/requirements.txt
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
python -m examples.tcat.run --diagnostics --fit
python -m examples.tcat.scipy_reference
python -m pytest -q tests/examples/tcat_integration.py tests/test_axial_diagnostics.py
```

Omit `--fit` for the forward checks and diagnostics. The integration tests
require the optional TCAT environment and run only when explicitly selected.
They exercise both first-order and limited transport. Each case fits one
activation enthalpy in dimensional and scaled coordinates using the same
observations within that case.

## Try limited second-order transport

Run `python -m examples.tcat.run --limited --fit` from the repository root.
The optional JAX transport path in circx 0.2.2
uses a conservative flux limiter, species-specific dispersion and two-stage
Runge–Kutta transport. In variable-speed mode it evaluates the velocity
inside the face flux. Both formulations solve the interior gas and surface
inventories together. The `--diagnostics` flag always reports the original
unlimited Crank–Nicolson comparison.

For Python, select `convection="upwind2"` and pass `limited=True` to
`bridge.prepare`. Keep the prepared solver for repeated rates and inlet
arrays of the same shape. TCAT builds the input objects outside JIT. The
compiled loop covers both transport half-steps, the reaction solve and
the validity checks. Inspect `prepared.integrate.contract["transport_substeps"]`
for the static number of substeps per half-step.

The example checks positivity and a one-parameter synthetic fit. Refine
space and time independently before interpreting fitted parameters. A
change of active limiter can affect the derivatives used in optimization.

## Fit with smooth second-order upwind

Run `python -m examples.tcat.run --smooth-upwind2 --fit` for a fixed-schedule
inverse fit. In Python, select `convection="upwind2"` and use
`bridge.prepare(..., limited=True, smooth="smooth_upwind2")` in this example.
This uses an upstream linear reconstruction with a smooth limiter and
RK2 transport. In this example bridge, setting only the grid to `upwind2` keeps the original
unlimited Crank–Nicolson path, which can produce negative oxygen before
the first reaction solve.

For this mechanism, start with zero gas and an empty surface or prescribe
an oxygen fill. The example reconstructs the trace oxygen molecule
coverage using the equilibrium relation, solves interior gas and surface
inventories together and checks the original residuals. No user seed
or imposed cap on the equilibrium constant is needed for the tested
switches. The installed equilibrium solver recognizes this dissociation
from the stoichiometry and uses limited transport with finite interior gas
exchange automatically. It does not import this example. Use
`scheme="cn"` with the installed compiler to compare the older split.
The optional integration tests exercise both the installed fit and the
independently scaled example on the same noisy observations.

## Fit with smooth transport

Run `python -m examples.tcat.run --smooth --fit` in the same environment.
This selects a regularized MUSCL reconstruction and a smooth carrier
constraint at fixed RK2 substeps. For Python use `bridge.prepare` with
`limited=True, smooth=True` on the declared second-order grid. Both fits
reuse one set of synthetic observations. They check recovery of a single
activation enthalpy and compare the two derivative audits. This tests
the discrete fit on a common grid. Check transport, split interval and
output spacing independently before interpreting fitted rates.

## What to expect from the baseline

- The public model specifies 21 nodes and second-order upwind. The fit uses
  11 nodes, first-order upwind, a 4 ms step and 433.15 K. Step 3 is in
  quasi-equilibrium. All changes happen in memory.
- Both velocity modes should agree across dimensional and scaled calculations
  to within 1e-11 in gas fractions and coverages. The solver checks the residual
  in the original units against 1e-10. Scaling uses the bed transit time and
  total gas concentration. Forward and reverse rates share a time scale.
  The equilibrium constant for step 3 retains its original value.
- The first activation enthalpy starts at 60 kJ/mol. All other parameters
  stay fixed. Both fits use the same observations with noise seed 71 and
  should recover the 62 kJ/mol target within 0.01 kJ/mol. Both derivative
  audits should report `verified`. This tests recovery for one synthetic fit.
- SciPy solves the discretized balances independently for two initial states
  and two rate vectors. Both implementations use the same transport matrices.
  Grid convergence requires a separate refinement study.

## Diagnose the first step

The two transport half-steps each last 2 ms. For interstitial speed
`u = superficial speed / void fraction`, spacing Δz, species dispersion Dᵢ
and full step h, the clean-bed oxygen front gives the following numbers.

| Quantity | Definition | Value for O₂ |
|---|---|---:|
| Half-step Courant number | u h / (2 Δz) | 0.3611 |
| Half-step Fourier number | Dᵢ h / (2 Δz²) | 0.2262 |
| Cell Péclet number | u Δz / Dᵢ | 1.5962 |
| Site to gas inventory ratio ρ | moles of sites / moles of gas in the same bed volume | 0.01932 |

With the same numbers and 18% inlet oxygen, the minimum O₂ mole fraction after
the first half-step is about −0.00470 for second-order upwind. First-order
upwind stays positive here. The integration test checks that the invalid
transport step is rejected before chemistry. These numbers alone cannot
guarantee positivity across stencils or species.

The [local CO₂ probe](bed_example/diagnostics.py) measures the response to
an infinitesimal CO₂ addition at a clean, oxygen-fed node. The dimensionless
load Λ is the change in uptake per change in available CO₂, on the gas
inventory basis. Holding gas fixed during the surface solve gives an output
slope of 1 − Λ. Here Λ is about 11,887, so that update would overdraw CO₂.
Solving for the gas inventory and coverages together gives a slope of
1 / (1 + Λ) with the load evaluated at the coupled solution, about 0.0000841
for the slope. The example uses that coupled solve in the interior and a
prescribed inlet. These local checks neither impose kinetic bounds nor
automatically switch schemes.

## Use the example from Python

```python
from examples.tcat.run import experiment
from examples.tcat.bed_example import bridge
from tcat_kinetics import mechanism

mech, run = experiment()
reactor = dict(mechanism.spec_reactor(mech), velocity="psu-variable", convection="upwind1")
prepared = bridge.prepare(mech, reactor, run, 0.004, scaled=True)
```

See [run.py](run.py) for the call to `tcat_fit.axial_fit.fit_joint_axial`.
Use `scaled=False` for the dimensional calculation. The [bridge](bed_example/bridge.py)
registers a temporary solver with [TCAT](https://github.com/TransientCatalysis/tcat-fit/blob/66d64d35c2b8415e3f4289db06cd03e8165caf64/src/tcat_fit/axial_fit.py#L200-L204)
and removes it when preparation returns or raises. Use a dedicated process
because the registry is shared by threads. The adapter passes velocity and
rate basis once. It leaves the installed packages unchanged.
See [velocity issue 4](https://github.com/gusmaogabriels/circx/issues/4)
and [startup issue 5](https://github.com/gusmaogabriels/circx/issues/5).

## Provenance

The bundled [five-step axial model](https://github.com/TransientCatalysis/tcat-data-standard/blob/9e47721d8fa3768ee878f10e1968e3ef19cc083f/examples/model-spec-co-ox-axial-tst.json) by A. J. Medford and the TransientCatalysis collaboration is reproduced unchanged under its declared [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. Its SHA-256 is `306b800fd7344c26ebda1315ea128470ddc493cd9b7561188817d5361d880349`. The upstream repository notice is included in `inputs/LICENSE`. The example builds on the [circx axial implementation](https://github.com/gusmaogabriels/circx/blob/v0.2.2/src/circx/mkm/reactors/tcat_declared.py) under the included MIT license. Exact source revisions appear in `sources.txt`. Each TCAT repository name begins with `tcat-`.

Run `python -m examples.tcat.adaptive` to compare limited upwind2 and MUSCL
on the 11-node synthetic switch. This forward example varies the maximum
transport substep while holding the coupled time interval fixed.

## Keep all five steps kinetic

With the same environment, run `python -m examples.tcat.finite`. This
synthetic pulse uses the original ten packed rate slots. Multiplying both
directions of the third step by ten preserves its equilibrium ratio. The
change in oxygen coverage at the first interior node measures the transient
response to that speed. The script also prints its derivative with respect
to log speed on a fixed transport schedule.

For a parsed single-site mass-action mechanism with an empty equilibrium
set, pass `chemistry="finite", scheme="inventory"` to
`circx.mkm.reactors.tcat_declared.compile_axial_integrator`. Supply the
complete rate vector including any dependent reverse rates. Each step may
exchange gas on at most one side. The mirrored outlet and per-species
dispersion are required. The inlet gas is prescribed. Interior gas and
coverages satisfy the coupled backward Euler equations. A failed step rejects
the trajectory. Check startup resolution, then refine space and time
separately before interpreting a fit.

## Use the installed axial solvers with tcat-fit 0.4.0

The example above keeps its pinned dependencies. In an environment with
tcat-fit 0.4.0, install `circx==0.2.2` and enable JAX x64 before starting Python.
Use the installed entry points directly. No call to `register()` is needed.

```python
from tcat_fit import axial_fit, solver_plugins

def prepare_bed(mech, reactor, run, dt, *, equilibrium=False):
    name = "circx-equilibrium-startup" if equilibrium else "circx-finite-inventory"
    pin = solver_plugins.canonical("plugin:" + name)
    return axial_fit.prepare(mech, reactor, run, dt, solver=pin)
```

For finite kinetics, select `plugin:circx-finite-guarded` to compensate
reversible rate products and subtraction, or `plugin:circx-finite-adaptive`
to apply compensation selectively. Both enable the quadratic retry. Compare
gradients against guarded mode before interpreting an adaptive fit.

To select another finite-rate stencil in tcat-fit 0.4.0, keep
`convection="upwind2"` and `outlet="psu"` in the TCAT reactor and use
one of the following solver names. Each plugin replaces the transport
reconstruction explicitly. These four use standard rate arithmetic.

| TCAT name before pinning | Resolved transport |
| --- | --- |
| `plugin:circx-finite-oweno3` | `oweno3` |
| `plugin:circx-finite-smooth-koren` | `smooth_koren` |
| `plugin:circx-finite-weno5z` | `weno5z` |
| `plugin:circx-finite-muscl-outlet` | `muscl_outlet` |

```python
pin = solver_plugins.canonical("plugin:circx-finite-oweno3")
prepared = axial_fit.prepare(mech, reactor, run, dt, solver=pin)
assert prepared.integrate.contract["transport"] == "oweno3"
```

A finite plugin requires a fully kinetic declaration. In this version
of tcat-fit the plugin interface uses the clean start. A reactor prepared
with a different initial bed needs that state supplied explicitly through
the [direct interface](../../docs/source/axial_options.md). Compare the
same initial states, inlet knots and reading times when changing solvers.

Save the pinned solver name and the exact input specification with each fit.
TCAT checks the installed version and source digest on replay. Use a mirrored
outlet, dispersion coefficients and a supported single-site mechanism.

* **Finite rates** keep every reaction kinetic. Supply a mechanism with no
  equilibrium rows. The transport schedule targets a nominal load of at most
  0.5 per RK2 step. On an empty interior surface a failed root proposal gets
  a second guess from a half step. The solver still advances the full interval
  and checks its original balances.
* **Equilibrium startup** requires a declared surface dissociation at
  equilibrium. It divides each of the first 24 output intervals into eight
  equal steps for transport and chemistry, linearly interpolating the inlet.
  The solver retains the supplied initial state and output times. Place
  switches on the input grid. The finer steps cannot recover missing inlet
  events.

Both paths check every transport stage and local solve. Compare predictions
at the same measurement times after refining the time step and mesh separately.
For a fixed startup duration in a refinement study, use
`compile_axial_integrator(..., startup_refinement=(intervals, subdivisions))`
and double the interval count when halving the time step. Check the equilibrium
approximation against the finite model over the parameter region used for fitting.
A small residual alone establishes neither discretization accuracy nor the
validity of a reduction.
