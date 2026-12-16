# Python problem interface

The Python interface integrates ODEs and regular semi-explicit index-one DAEs
on a supplied grid. The historical `circx.solve`
retains its surface-PSSH PFR contract.

```python
import jax
import jax.numpy as jnp
import circx as crx

jax.config.update("jax_enable_x64", True)
problem = crx.ODEProblem(rhs=dynamics, initial=initial, admissible=domain)
method = crx.BackwardEuler(newton_iters=12, root_atol=1e-10, root_rtol=1e-8)
result = crx.simulate(problem, parameters, grid=times, method=method)
```

## Equations, state and method

`rhs(t, state, parameters)` is a pure JAX function returning the state's shape
and dtype. States are nonempty flat real vectors. `admissible` returns one
Boolean. Its default permits any finite state, including negative coordinates.
A chemical adapter may instead enforce nonnegative inventories.

`ODEProblem` is a PyTree with a live initial state and static callbacks.
Parameters are supplied separately and stay live to autodiff. Close over the
method configuration when applying `jax.jit`. Host-side JSON preparation is
separate from numerical tracing.

Each adjacent pair in `grid` is a backward-Euler step. The grid also specifies
saved endpoints. Root tolerances control the algebraic defect and do not
control time-discretization error. Refine the grid to assess temporal accuracy.
For adaptive internal steps use the separate Python entry point below.

## Semi-explicit index-one DAEs

`DAEProblem` takes `rhs(t, x, z, p)` for the differential rate and
`constraint(t, x, z, p)` for the algebraic residual. Both return flat vectors
with the shape and dtype of their respective blocks. The initial vectors
must share a floating dtype. The optional `admissible(t, x, z, p)` returns
one Boolean. All three callbacks must tolerate evaluations at Newton trial
points. Both initial vectors are live PyTree leaves.

```python
problem = crx.DAEProblem(
    rhs=lambda t, x, z, k: -k*z,
    constraint=lambda t, x, z, k: z-x**2,
    initial_x=jnp.ones(1), initial_z=jnp.ones(1),
)
method = crx.BackwardEuler(root_atol=1e-13, root_rtol=1e-13, constraint_atol=1e-13)
result = crx.simulate(problem, jnp.array(0.7), grid=jnp.linspace(0., 2., 101), method=method)
x, z = result.states.T
```

The solver checks the supplied initial constraint and solves both blocks at
each endpoint. A row of `result.states` contains `[x, z]` at the same time.
Differential rows use `root_atol + root_rtol*abs(x_previous)`.
`constraint_atol` bounds the absolute value of each algebraic residual at
initialization and at every step. Supply a positive scalar or a vector in the
units of the constraint equations. Inconsistent initialization returns a
failed result, including for a single-time grid.

Choose a smooth branch with nonsingular algebraic Jacobian and regular
backward-Euler step Jacobian. The solver rejects detected singularities. The
determinant checks give no conditioning or trajectory-error bound. When
differentiating parameter-dependent initial conditions, supply both blocks
as differentiable functions on the same constraint branch. The nonlinear
example above is tested against a discrete analytical control through the
observed objective Hessian.

## Select species at PSSH or reactions at partial equilibrium

`chemical_dae` builds the balance from a static species-by-reaction matrix.
Use one column per reversible pair and return its forward and reverse rates in
the same order. For example, consider gas adsorption into a finite surface
inventory followed by product formation, with all three coordinates in mol.

```python
def rates(t, y, k):
    adsorption = k[0] * y[0] * (1 - y[1])  # one mol of sites
    conversion = k[2] * y[1]
    return jnp.array([adsorption, conversion]), jnp.array([k[1] * y[1], 0.])

part = crx.chemical_dae(
    [[-1, 0], [1, -1], [0, 1]], rates, jnp.array([1., 0.5, 0.]),
    equilibrium_reactions=[0],
)
k = jnp.array([10., 10., 1.])
out = crx.simulate(part.problem, k, grid=jnp.linspace(0., 1., 101))
assert out.success
gas, adsorbed, product = part.species_states(out.states).T
```

Here partial equilibrium sets the forward and reverse adsorption rates equal.
Gas and adsorbed inventories together still supply product. To test PSSH on
the adsorbed species instead, use `pssh_species=[1]` and initialize at
`[1., 10./21., 0.]` for these constants. That choice sets adsorption minus
desorption minus conversion to zero and neglects accumulation in that
adsorbed inventory. Apply site balances in the state definition, as in the
vacancy factor above. Supply a separate `transport(t, y, p)` callback for the
open-reactor balance. Both selections are optional and may be combined.

In matrix form let **D** be the identity with a zero diagonal entry for
each PSSH species. Let **M**ₑ contain the selected equilibrium columns.
The balance is **D**ẏ = **b** + **M**ₑ **λ**, where **b** is transport plus
production from the remaining finite reactions. The unknown flux **λ**
keeps the equilibrium constraints satisfied as the reactor changes. A basis
of the left nullspace of **M**ₑ eliminates **λ**. A second decomposition
separates the surviving time derivatives from any zero-production rows.
This also covers an equilibrium reaction involving a PSSH species. For
mixed state units, include the constant factors converting reaction extents
to each state coordinate in the columns. Specify tolerances in the resulting
solver coordinates and check errors in the original species units.

On an already consistent, regular state, `part.species_velocity(t, state, p)`
returns the time derivative in original species order. Pass a single row of
`out.states`. For a DAE with algebraic residual `g(t, x, z, p)`, it solves
`g_z dz/dt = -(g_t + g_x dx/dt)` at fixed parameters. This includes changes
in a prescribed temperature or feed through the supplied callbacks. Use a
one-sided smooth segment at a forcing breakpoint. This physical velocity
can inform a step proposal. The public `simulate` still uses its supplied
grid and checks the constraint residual at each accepted endpoint.

The selection stays fixed during the solve. Supply a consistent initial
condition and a locally independent, regular set of constraints. The existing
`simulate` failure diagnostics apply. Check the reduced trajectory and the
sensitivities of the intended measurements against the finite-rate calculation
over feed changes.

## Adaptive internal steps between observations

Build a stepper once for an ODE, a regular semi-explicit DAE, or a fixed
partition returned by `chemical_dae`. Supply observation times and known
forcing breakpoints in increasing order. Scalar or per-coordinate displacement
limits use the units of the returned state (gas and surface species for a
chemical partition, supplied ODE coordinates or concatenated DAE coordinates
otherwise).

```python
forward = crx.make_manifold_stepper(problem, method, loop="while")
for_fit = crx.make_manifold_stepper(problem, method, loop="bounded", max_attempts=512)
out = for_fit(parameters, times, max_step=0.05, change=change_limits)
```

Both modes use the same coupled backward-Euler endpoint and acceptance checks.
`while` exits as soon as the interval is complete and supports forward
sensitivities. `bounded` uses a static attempt budget per interval and supports
reverse gradients of a scalar fit objective on regular successful trajectories.
Tune the illustrated step size and budget to the experiment. Check `out.success`
before scoring a fit. A rejected trial leaves the previous state in place and
retries with a shorter step. An exhausted interval and later observations return
NaNs. A displacement cap controls state movement. Check temporal accuracy by
refinement or an independent trajectory comparison.

## Result contract

The returned `FiniteRateResult` contains `ts`, `states`, `success`,
`step_success`, `residual_norm` and `newton_steps`. A failed endpoint and its
unattempted suffix contain NaNs. Accepted prefix values remain available.

Check success before using results. For first derivatives, differentiate
`result.states`, not Boolean diagnostics. JVP/VJP qualification applies to
accepted regular implicit roots. This interface does not advertise general
Hessian, arbitrary DAE or automatic PDE support.

## Registered input models

`circx.models.prepare_spec` validates host data and returns the problem, live
parameters, grid and method. The schema currently covers three dimensionless
examples: a damped oscillator, gas-only reversible A/B batch chemistry and the
same chemistry in an equal-flow CSTR. It rejects unknown fields, unsupported
model names, invalid state domains and unordered grids.

These examples are not a general chemical-mechanism input language. Arbitrary
supported equations use Python callbacks. Richer mechanism, reactor and spatial
builders can be added without changing the numerical problem boundary.

The Python preparation function does not change global JAX precision. Enable
x64 before constructing float64 inputs. The explicit CLI simulation command
configures precision for its own process.

### Transient axial beds with declared surface limits

On a supplied axial grid, `circx.mkm.reactors.tcat_declared.compile_axial_integrator`
returns a full-field integrator and an outlet function. Choose the chemistry
from the mechanism declaration. Use `equilibrium` for an equilibrated step,
`denominator-qss` for a Briggs–Haldane rate, `lump` for inverse vacant-site
dependence, and `vanish` for declared vanishing surface inventories. The last
two modes solve for positive auxiliary variables in logarithmic coordinates.
For one elementary desorption equilibrium in mole-fraction units,
`desorption_seed(mech, operators["concentration_total"])` from
`circx.mkm.reactors.tcat_desorption` supplies an optional
`node_factory` that reconstructs the trace adsorbate from its equilibrium
constant. Each accepted reaction step also satisfies the original balances.

For a single surface equilibrium `P + * ⇌ Y + Z`, the default
`scheme="auto"` recognizes either direction and allows identical fragments.
It selects finite gas exchange when the outlet is mirrored (`psu`), each
kinetic step has gas on at most one side, dispersion is supplied and there
is no custom node factory. This also applies to registered equilibrium fits.
The inlet remains a reservoir. Interior gas and surface inventories advance
together. The equilibrium relation supplies a Newton proposal. The full
balances determine acceptance and implicit sensitivities.

Inspect `integrate.contract["operator"]` to see the selected split.
`rk2-finite-qe-be-rk2` uses smooth limited transport on the declared
stencil. The schedule uses the feed composition and dispersion. Both
Runge–Kutta stages check local carrier availability. If local carrier falls
too low, reduce the time step or increase `transport_substeps` per half-step.
Keep the schedule fixed across a fit. Automatic sizing above 4096 substeps
requires an explicit choice. Inspect `first_transport_domain` and
`second_transport_domain` in `integrate.with_diagnostics`. The historical
keys `first_cn_domain` and `second_cn_domain` report the same checks.

Use `scheme="inventory"` to require this structure. For other mechanisms
the default retains the supplied Crank–Nicolson operators and prescribed
gas reaction step. Pass `scheme="cn"` to reproduce that split explicitly.
An unrestricted second-order stencil can yield negative gas concentrations
at a sharp front even with very small time steps.

Pass `k, inlet, theta0, c0` to `outlet.all` for outlet mole fractions.
The inlet and initial gas concentrations use the molar units of the transport
operators. `integrate` returns gas concentrations, coverages and the largest
unscaled residual of the local equations. Failed numerical trajectories give
NaNs and an infinite residual. Repeating a run with a smaller time step tests
discretization error separately.

To call these modes from a compatible TCAT fit, import
`register` and `solver_name` from `circx.mkm.reactors.tcat_fit`.
Call `register()` before preparing the fit, then pass, for example,
`solver=solver_name("desorption-equilibrium", "psu-variable")` to
`tcat_fit.axial_fit.prepare`. The name records the chemistry, the prescribed
velocity law and a digest of the installed circx sources. Set the reactor's
velocity to the same value. A mismatched velocity fails at preparation.

In the fully dynamic method-of-lines model, passing `transport="muscl-minmod"`
to `circx.mkm.reactors.tcat_full.build_full_model` selects conservative, slope-limited
advection. The stencil is part of the model specification for comparisons.

### Smooth second-order upwind in the full kinetic model

For an isothermal bed with the PSU outlet convention, select the transport
explicitly. The parsed mechanism must retain all finite-rate steps.

```python
from circx.mkm.reactors.tcat_full import build_full_model

model = build_full_model(
    mech, bed, grid, operators,
    transport="smooth_upwind2",
    velocity="psu-variable",
    rate_basis="per-catalyst-mass",
)
problem = crx.ODEProblem(model.rhs, model.pack(c0, theta0), model.admissible)
result = crx.simulate(problem, (k, inlet_times, inlet_c), grid=times)
if not result.success:
    raise RuntimeError("Check the first rejected step before using the trajectory")
```

Here `k` contains all rate slots, including any derived reverse rate.
Use the rate basis and velocity law of the experiment. The smooth limiter
acts on the dimensionless advective flux, so variable velocity enters once.
It retains the second-order correction on resolved monotone ramps and
reduces it near extrema. The inlet and last donor have zero correction.
The final half-cell has zero advective divergence and a mirrored diffusive
boundary. Species-specific dispersion and surface kinetics are unchanged.

This option reuses the spatial reconstruction from the smooth transport
stage. The explicit stage also budgets carrier capacity using a finite
step size. In this continuous right-hand side, the implicit solve checks
the domain at each accepted state instead. Keep the time grid fixed when
checking derivatives, then refine time and space separately at the same
measurement times. Selecting only `grid.convection="upwind2"` keeps the
original unrestricted stencil.

## Reuse a compiled solve

For repeated evaluations, keep the solver function, array shapes, data types
and static loop counts fixed. Pass changing states and physical coefficients
as array arguments. Enable double precision before creating arrays. Call
`jax.block_until_ready` before stopping a timer, and separate the first
compilation from repeated calls.

The transport kernel accepts a normalized field with one row per dynamic
cell. The inlet is a separate vector. The following example advances a
two-species field twice with the same compiled function.

```python
import jax
import jax.numpy as jnp
from circx.core.integration.transport import transport

jax.config.update("jax_enable_x64", True)
field = jnp.zeros((10, 2))
feed = jnp.array([0.18, 0.0])
weights = jnp.ones(2)
fourier = jnp.array([0.23, 0.14])

def advance(y, co):
    return transport(y, feed, co, fourier, weights, substeps=2)

step = jax.jit(advance)
field, ok = step(field, 0.36)
assert bool(ok)
field, ok = step(field, 0.32)
assert bool(ok)
```

Courant and Fourier numbers refer to the whole requested interval. Use
positive weights to track the remaining carrier fraction. A false status
rejects the step. The limiter is piecewise differentiable, so check
one-sided sensitivities near a change of active face. A valid state still
needs time and space refinement for the requested accuracy.

For the experimental CSP integrator, `circx.core.csp_integrator.solve_padded`
returns fixed-size time, state and residual buffers plus a count of valid rows.
Use the count to mask padding inside JAX. The convenience function `solve` in
that module returns trimmed host arrays and measures one call by default.
Set `benchmark=True` for three warmups and the median of seven timed calls.
