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

## Optional scaling of coupled solves

Set `method=crx.BackwardEuler(scaling="auto")` to let the solver choose
numerical coordinates for each coupled Newton correction and implicit
derivative. The default `scaling=None` keeps the original solver.

The automatic mode uses the ordinary solve when row and column maxima
lie between the square roots of the smallest normal and largest finite
numbers, and the ratio of largest to smallest peak is at most
`eps**(-1/4)` for the working precision. Otherwise it uses the physical
residual tolerances and Jacobian to choose powers of two for state and row
scales. This is a magnitude test. It cannot detect all ill-conditioned
systems or select a physical branch.

To bypass that screen, supply `scaling=(state_scales, row_scales)`.
Each scale is a positive, finite, normal static scalar or a vector in
differential then algebraic order. The scaled solve checks the factored
operator and its transpose on a basis, which can be expensive. It falls
back to the original coordinates if the scaling or factor checks fail.
An active algebraic elimination plan keeps its own solver in automatic
mode and rejects explicit scales.

Keep callbacks, clocks and returned states in physical units. Convert
absolute state and constraint tolerances with their rows when changing
units. The solver cannot infer those conversions. Check time resolution
and derivatives separately, especially for extreme right-hand sides.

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

By default, `chemical_dae` and `make_partition_screen` require finite,
nonnegative species in the original order. Signed solver coordinates are
allowed. For ordinary rate callbacks, supplying `admissible(t, y, p)`
replaces this default. Include all required species and site checks in
that predicate. The built-in `RouteMassAction` checks always apply in
addition to any supplied predicate. An infeasible root can cause a failed
step even when another branch is feasible. Check `success` and refine.

For equilibrium partitions, use `part.species_states(out.states)` to
recover concentrations. Each row uses the initial state or zero as its
reference to reduce cancellation. The solver uses the same reconstruction
for its domain check. The two formulas agree in exact arithmetic. Their
rounded values can differ near a switch, where differentiation follows
the selected formula. Use `part.species_velocity` for rates of change.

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

### Automatic elimination for mass action

Supply `RouteMassAction` as the directional rate law to opt into a smaller
nonlinear solve. For example, take reversible adsorption of A and conversion
of the adsorbate to P. The second row counts occupied sites on a unit pool.
The steady intermediate satisfies $10 A (1-I) = 11 I$.

```python
import circx as cx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
M = [[-1, 0], [1, -1], [0, 1]]
law = cx.RouteMassAction(
    M, lambda t, k: (k[:2], jnp.array([k[2], 0.])),
    pools=[[0, 1, 0]], capacities=[1.],
)
part = cx.chemical_dae(M, law, [1., 10./21., 0.], pssh_species=[1])
out = cx.simulate(part.problem, jnp.array([10., 1., 10.]), grid=jnp.linspace(0., 1., 101))
assert out.success
A, I, P = part.species_states(out.states).T
assert jnp.max(abs(I - 10*A/(11 + 10*A))) < 1e-10
```

Construct the law once outside JIT. Use integer reaction columns on a
common inventory basis. The compiler appends the implied vacancy rows
`-pools @ M`, then reads reactant and product powers from negative and
positive entries. Each power can be at most two. Pass variable coefficients
through `coefficients(t, parameters)`. Coefficients, species and vacant
sites must be nonnegative. Use the original callback interface for other
rate laws, mixed unit conversions, or species that occur on both sides
of a reaction and cancel out of its signed column.

The same vacancy calculation feeds the rates and the domain check.
It retains the low-order terms of each site balance to resolve small
vacancies near saturation. A stored positive subnormal can round to zero
during arithmetic. If that loss could use up the remaining sites, the
domain check rejects the state. Use units that keep intermediate values
in the normal floating-point range. The calculation takes quadratic work
in the number of occupied terms per pool, counting each nonzero bit in
an integer site count as one term.

For kinetics affine in the algebraic variables, each trial at fixed
differential state solves a linear system. This includes compatible
combinations of PSSH and QE. When a transport callback and PSSH are both
present, CircX retains the coupled solve. A transport source can introduce
additional roots even when the reaction law is linear. For pure QE the
constraints contain only reaction rates. The original constraints test
every candidate.

For nonlinear PSSH without transport, let $S$ contain the selected rows.
An SVD of $S$ gives a basis $N$ for its right null space. The balanced
rate vector has the form $r=N j$. The compiler inverts supported
two-site exchanges, then reconstructs remaining linear coverages from
the rate laws. A tree of affine relations in a single vacancy is solved
by substitution and the site balance. A square linear block can instead
use a dense solve. The remaining nonlinear equations determine $j$.
This path requires independent balance rows, fewer routes than eliminated
variables and one remaining nonlinear rate equation per route.

Unsupported layouts use the coupled DAE. An invalid, stalled or inaccurate
proposal gets one coupled attempt from the original seed. Each attempt
has the configured Newton budget and `newton_steps` counts both. Initial
consistency, admissibility, original residuals and regularity still apply.
Derivatives use the original implicit equations. Compare on a regular
physical branch, since several branches can share a small residual.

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

#### Stiff finite inventory steps

With JAX x64 and a positive iteration budget, the finite axial integrator
screens the largest forward or reverse turnover per step against the
requested absolute residual tolerance. The screen uses unit coverage, the
gas activity at total concentration, the inventory conversion and float64
epsilon. It chooses arithmetic and does not bound the error.

When roundoff at that scale can exhaust the budget, the reaction step
solves all kinetic extents together. It retains two float64 words through
the state reconstruction and the full gas and surface balance checks.
The inlet gas remains prescribed. No extra physical time step is taken.
This branch supersedes the ordinary coverage seed and quadratic proposal.
An inadmissible state or a failed residual check invalidates the trajectory.
The implicit derivative follows the accepted extent equations at a regular
root with the numerical branch and time grid fixed.

For a single step, `integrate.reaction_step(C, theta, k)` returns
`state_low` in gas then surface order for x64 finite solves. Its sum with
the exported state defines the reaction state for the residual check.
Use higher precision to inspect that sum. Transport, observation and the
next interval take float64 fields. Recomputing a stiff residual using
only those fields can exceed the tolerance even for a valid two-word
root. For example, a unit step of reversible adsorption with equal
forward and reverse rates of $2^{54}$ at unit prescribed activity and
zero initial coverage gives coverage $2^{54}/(1+2^{55})$. Rounding to
one half changes its balance residual to one half.

The single-node helpers retain their original arithmetic. The screen
applies to the batched reaction step in the integrator. As for compensated
rates, use well-scaled inputs within the normal float64 range. This
check does not establish root uniqueness, time or space resolution,
or relative accuracy of a vanishing derivative.

#### Optional compensated finite rates

For a single-site finite mechanism with diagonal gas exchange, enable JAX
x64 before building inputs. A compatible TCAT installation can select
`solver="plugin:circx-finite-guarded"` in `tcat_fit.axial_fit.prepare`.
This entry point uses the existing limited inventory scheme, the finite
startup seed, a nominal transport target of 0.5, guarded arithmetic and
a quadratic retry. TCAT still determines which initializations it supports
for plugins. To supply an independently prepared state or change one option
at a time, use the Python compiler directly.

```python
from circx.mkm.reactors.tcat_declared import compile_axial_integrator

integrate, outlet = compile_axial_integrator(
    mech, bed, grid, operators, velocity="psu-variable", rate_basis="per-site",
    chemistry="finite", scheme="inventory", startup_seed=True,
    transport_target=0.5, rate_precision="guarded", quadratic_retry=True,
)
gas, surface, worst = integrate(k, inlet, theta0, c0)
```

The defaults are `rate_precision="standard"` and `quadratic_retry=False`.
Guarded mode keeps high and low words through the vacancy calculation,
mass-action products and reversible subtraction. It returns float64 net
rates and uses them in both node types, their certificates and implicit
derivatives. Inputs, activity conversion, transport and linear solves
retain their working precision. Use well-scaled rates and activities.
The splitter multiplies operands by $2^{27}+1$ and requires finite normal
intermediates for nonzero terms. Check performance and accuracy on the
target backend. Compilation and execution can both cost more.

The retry applies only to mechanisms with a pure quadratic surface term.
If continuation fails, it tries a correction along the dominant quadratic
reaction and scores the complete proposal. Distinct feasible trial roots
separated by more than $10^{-10}$ in coverage veto that correction.
The original full-step equations still determine acceptance and derivatives.
This local test cannot certify global uniqueness or prevent an invalid
transport step.

For a fixed-equilibrium speed perturbation, optionally pass
`log_speed_steps=(2,)` to the guarded Python compiler if the third step
is reversible. Append a signed scalar to the packed base vector with
`jnp.append(k, z)`. The net rate for this row becomes
$\exp(z)(r_f-r_r)$. A tuple of distinct zero-based step positions uses
one appended value per position, in tuple order. Keep base constants
unchanged for the selected speed shift. Recompute any rate-dependent
prehistory using the physical constants with the shift applied to both
directions. Only the direct Python API accepts these extra coordinates.
Externally multiplying independent rate slots can lose precision when
their adjoints nearly cancel. Always verify gradients and fitted targets
under independent time and space refinement.

#### Adaptive rates and endpoint refinement

Choose `rate_precision="adaptive"` on the same x64 finite inventory solver
or use `solver="plugin:circx-finite-adaptive"` with a compatible TCAT
dispatcher. The plugin also enables quadratic retry, startup seeding and
the 0.5 nominal transport target. Existing defaults stay unchanged.
For each reaction with ordinary gross contributions $a,b$, adaptive
mode selects compensated arithmetic when

$$
(d+2)\epsilon (|a|+|b|) > \mathrm{rate\_rtol} |a-b|,
$$

where $d$ is the largest monomial degree and $\epsilon$ is binary64
machine epsilon. The default relative threshold is `1e-10`. A smaller
`rate_rtol` selects more compensation. This screen estimates local
cancellation only. It assumes well-scaled normal intermediates. It cannot
recover inputs already rounded or bound trajectory or derivative error.
The fast path multiplies factors in packed column order. The ordinary
solver may round differently. Inspect a single cell with
`integrate.rate_mask(C, theta, k)` at the actual reaction state.
Endpoint gas after the second transport step can give different decisions.

JAX differentiates the selected branch. A finite perturbation can cross
a switch. Both candidates are computed to preserve reverse differentiation
through batched implicit solves. Benchmark execution on your backend.
For cheaper trial fits use standard rates followed by a guarded check.

```python
from circx.mkm.refinement import refine_fit

audit = refine_fit(
    x_standard, standard_residual_jac, guarded_residual_jac, guarded_minimize,
    lower=lower, upper=upper, gtol=1e-7, atol=1e-9, rtol=1e-8,
)
if not audit.accepted:
    raise RuntimeError("Guarded endpoint check failed")
x_final = audit.x
```

The two callbacks return the float64 weighted residual vector and its
Jacobian, in identical parameter coordinates, with identical data,
forcing, discretization and bounds. Include any rate-dependent initial
state. Mark a rejected trajectory with nonfinite outputs. The JIT check
compares each residual, Jacobian entry, half squared loss and gradient
component against `atol + rtol * abs(guarded_value)`. It also checks the
infinity norm of the unit projected-gradient step against `gtol`.
Choose tolerances and coordinate scaling for your problem. Only box
constraints and fixed weighted least squares are handled.

The host calls `guarded_minimize(x)` once if needed, expecting a new
parameter vector. Use `None` for audit only. A nonfinite guarded
evaluation rejects the starting point. After restart, acceptance requires
guarded stationarity and no increase in guarded loss beyond tolerance.
Check `audit.final.max_ratio` separately for disagreement that remains
with the cheaper model. The check does not establish global optimality,
mesh convergence, or identifiability.

For sharp fronts, the direct Python inventory interface also accepts
`grid.convection="muscl"`, using the existing smooth MUSCL face
reconstruction. Specify this explicitly on the parsed grid. Check the
returned transport contract. This changes the discrete spatial operator.
Compare slopes and measured outputs on multiple space and time grids,
including a finite difference sweep. Feasible states alone can hide
unreliable sensitivities.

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
