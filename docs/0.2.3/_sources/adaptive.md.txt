# Choosing a resolution for a prediction

These opt-in Python functions keep numerical decisions separate from the
fixed-grid solver. Start with a tolerance on the result you plan to use.
For example, a gas reading and a site fraction generally require different
absolute tolerances. When fitting a parameter, also check how the prediction
changes with that parameter.

## Integrate an extent and check its derivative

The following example starts with one mole of A in a closed vessel. The
second state accumulates the moles consumed. The parameter is the first-order
rate coefficient in inverse seconds.

```python
import circx as cx
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
batch = cx.ODEProblem(lambda t, x, k: -k*x, jnp.ones(1))
model = cx.with_integrals(batch, lambda t, x, k: k*x, jnp.zeros(1))
plan = cx.simulate_adaptive(
    model, 1., grid=np.linspace(0., 2., 17),
    atol=.001, tangent=1., max_refinements=10,
)
if not plan.success:
    raise ArithmeticError(plan.reason)

def reacted(k):
    return cx.simulate(model, k, grid=plan.grid).states[-1, 1]

amount, derivative = jax.value_and_grad(reacted)(1.)
```

The analytic amount is $1-\exp(-2)$ mol and the derivative is
$2\exp(-2)$ mol s. Run `python examples/adaptive.py` to check both.
The integrand receives the same physical arguments as the original right
hand side. It returns a vector with the same shape and dtype as the initial
integrals. Integral states follow the differential states and precede any
algebraic states. For directional extents use separate forward and reverse
molar rates. Their difference gives net progress.

### What the pilot checks

- Supply a strictly increasing observation grid. Include known inlet switches
  and pulse edges in `breakpoints`. The pilot always retains those times.
  Backward Euler evaluates the source at the right endpoint. For a square
  pulse use the convention `(t > start) & (t <= stop)` to integrate the
  preceding interval. Uniform refinement can repeatedly miss a narrow pulse.
- The host bisects each interval and retries rejected solves. It compares
  values at the original times and breakpoints. The default checks the whole
  state. To select an observable pass `observe(times, states, parameters)`.
  A parameter PyTree tangent adds a directional derivative as a second
  slice on the leading axis. Supply absolute tolerances in the respective
  units, broadcastable to the resulting array.
- The maximum absolute change divided by
  $a+r\max(|u_{old}|,|u_{new}|)$ must be at most one on two successive
  refinements by default. Here $a$ is positive `atol` and $r$ is nonnegative
  `rtol`. Rejection breaks the sequence. The initial comparison is absent
  and appears as infinity in `plan.changes`.
- `plan.solution` holds the full fine-grid result on success and is
  `None` on failure. The last attempted grid remains available for diagnosis.
  A successful pilot provides empirical evidence at the selected points.
  It cannot bound unsampled peaks. Check the grid again if parameters move.
  Differentiate the fixed-grid replay. The host decisions are discrete.

## Scales and constraints

Install the optional `units` dependencies for exact dimensional algebra.
Supply a physical reference value for each independent dimension. For a
length of 10 m and speed of 2 m per second the inferred time is 5 s.

```python
from circx.units import reference_scales

scales = reference_scales(
    {"length": (1, 0), "speed": (1, -1), "time": (0, 1), "k": (0, -1)},
    {"length": 10., "speed": 2.},
)
scaled = cx.nondimensionalize(batch, time_scale=scales["time"], state_scales=[1.])
```

The basis is length and time in this example. The units module constructs
the remaining scales from the repeating quantities using the
[Buckingham groups](scaling.md). Use a single coherent unit system.
The scaled solver uses $t/t_*$ and $x_i/x_{*,i}$. Supply its grid and
tolerances in scaled units. Parameters and user callbacks stay in the
original units. Convert outputs back by multiplying by the state scales.
For a regular semi-explicit index-one DAE supply both differential and
algebraic state scales, plus `constraint_scales` for the residual rows.
Keep reference values fixed during a fit.

For an invertible mass matrix use
`cx.mass_matrix_problem(mass, source, initial)` with callbacks
`mass(t, x, p)` and `source(t, x, p)`. It solves $M\dot x=f$ at each
evaluation. A singular initial matrix fails the domain check. Supply
algebraic constraints explicitly using `DAEProblem` for the supported
index-one case. Rescaling does not remove physical time scale separation.

## Conservative transport and replay

```python
field = jnp.array([[.2], [.1], [0.], [0.]])
args = (field, None, 1.5, jnp.array([.02]), jnp.ones(1))
pilot = cx.adaptive_transport(*args, scheme="smooth_muscl")
if not pilot.success:
    raise ArithmeticError("transport budget or domain")
out = cx.replay_transport(*args, scheme="smooth_muscl", schedule=pilot.schedule)
assert out.success
```

The arguments are the nonnegative cell fractions, inlet vector or `None`
for periodic flow, Courant number, one Fourier number per species and
positive inventory weights. The Courant and Fourier numbers span the whole
interval. A supplied inlet is constant over this interval and selects the
mirrored half-volume outlet. A positive optional `carrier_feed` multiplies
the base speed by the inlet carrier factor divided by the local slack
$1-w^T y$. The flow direction is positive. The donor speed check excludes
the mirrored outlet when the advective stencil is independent of its velocity.
Diffusion and physical bounds still include the outlet.

For `upwind1`, `upwind2` (default) and minmod `muscl`, a conservative
face limiter checks species and complementary carrier budgets at each RK2
stage. It permits some peak overshoot. Decrease `max_fraction` to check
transport accuracy. Increase `budget` for more attempts. The result contains
`state`, `success`, net `boundary_transfer` in normalized cell inventories,
the padded `schedule`, accepted `steps` and `rejected` attempts. A failed
advance returns NaN states. Check success before replay. Replay checks both
stages again and keeps the fractions fixed for JAX differentiation.
At limiter switches the active derivative can change abruptly.

Starting with 0.2.3 the three schemes above limit each species separately
before checking the shared carrier reserve. This keeps a trace gas from
limiting an independent species at fixed speed with spare carrier.
Variable speed and a binding carrier reserve can still couple the gases.
Use the actual face transfers for balances. The internal per-face limiter
diagnostic reports the smallest multiplier across species.

For open `upwind2`, the centred inlet advection is bounded between zero
and 1.5 times the prescribed donor flux. With just one interior cell and
the outlet half-cell, the inlet uses the prescribed donor directly.
The last two faces share a nonnegative advective flux. Dispersion is
added separately and can have either sign. The mirrored outlet still has
zero advective divergence. At zero donor flux the boundary uses a closed
branch. Check a one-sided perturbation when opening a feed.
Results and sensitivities can change where these limits apply.
The smooth and experimental higher-order schemes use separate reconstructions.

### Experimental higher-order axial transport

See [axial solver options](axial_options.md) for compact stencils, TCAT
entry points, derivative checks and timing guidance.

Use `scheme="weno5z"` on a uniform grid with at least five nodes, counting
the inlet if present. This reconstructs the positive-flow advective flux
with [WENO-Z (Borges et al., 2008)](https://doi.org/10.1016/j.jcp.2007.11.038)
in the interior. The weights use the
[Jiang–Shu smoothness indicators](https://doi.org/10.1006/jcph.1996.0130)
with a squared WENO-Z correction and a small relative regularization.
Fifth order applies to smooth spatial advection with inactive limits.
Dispersion and the [two-stage SSP Runge–Kutta advance](https://doi.org/10.1137/S003614450036757X)
remain second order. Finite-inventory backward Euler kinetics remain
first order in time.

For an open bed, the inlet face stays prescribed. The first interior
face uses a regularized harmonic slope. Both terminal faces repeat one
upwind-biased advective flux computed from the last three nodes. For
nodal fluxes $f_i$ ending at node $N$, the candidate before limiting is
$(-f_{N-2}+5f_{N-1}+2f_N)/6$. The coefficients come from the third-order
upwind reconstruction in [Shu (1997)](https://ntrs.nasa.gov/api/citations/19980007543/downloads/19980007543.pdf#page=14).
CircX repeats that candidate on the two terminal faces. This
leaves the outlet half-cell with zero net advection and zero dispersive
flux through the exit. With zero dispersion that half-cell receives no
transport signal. Use the penultimate cell to diagnose transport in that
limit. The open-grid control `scheme="muscl_outlet"` uses the same boundary
treatment and safety checks with a regularized interior slope in the
[MUSCL family (van Leer, 1979)](https://doi.org/10.1016/0021-9991%2879%2990145-1).

Both choices limit the advective candidate to between zero and 1.5
times its donor flux. Each species first limits its own correction.
A shared face factor then protects the remaining carrier inventory.
This two-stage correction is specific to CircX. The principle of limiting
the flux difference from a conservative low-order update follows
[flux-corrected transport (Zalesak, 1979)](https://doi.org/10.1016/0021-9991%2879%2990051-2).
With frozen velocity, the limiter also checks the current component
ranges including the inlet, with roundoff allowance. Variable velocity
can change component extrema. Always check the returned success flag.
Limiters can change branches. Test sensitivities on a fixed schedule
and refine the grid and time step independently.

For the direct axial compiler, use `grid.convection="weno5z"` or
`grid.convection="muscl_outlet"` with `scheme="inventory"` and the
mirrored `psu` outlet. These options are available through the CircX transport
API and the direct compiler with a compatible grid object. The stock
TCAT grid parser does not accept these two names. Existing defaults
are unchanged.

The prescribed inlet uses the supplied flux at the first face. Boundary
accuracy differs from the periodic interior. Check the actual outlet
and the requested sensitivity under independent mesh and time refinement.
The frozen-velocity range limiter uses the first matching cell when
several cells attain the same extremum. At such ties the selected
derivative can depend on the direction of perturbation. Use one-sided
checks when a perturbation introduces an absent species. Near carrier
depletion, variable velocity can require many substeps. Prefer double
precision and check the step budget and mass balance.

The [outlet sensitivity benchmark](examples/outlet_sensitivity.md) shows how
to distinguish a change in the interior reconstruction from a change at the
exit. It includes a fine-grid case in which the original scheme is more
accurate.

### Differentiate a fit through transport

Use `scheme="smooth_muscl"` or `scheme="smooth_upwind2"` with a **fixed replay schedule** when the fit
needs smooth derivatives. Run the pilot once, outside the differentiated
function. The example below varies a first-order rate in one cell. One
backward Euler step of one second maps its initial fraction of 0.5 to 0.25
at the reference rate of one per second. At this point the two adjacent
slopes tie. Ordinary minmod has two different one-sided derivatives here.

```python
import circx as cx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

def reading(log_rate):
    reacted = .5 / (1 + jnp.exp(log_rate))
    y = jnp.array([.0625, .125, reacted, .375, .32, .11])[:, None]
    result = cx.replay_transport(
        y, None, .25, jnp.array([.015625]), jnp.ones(1),
        schedule=jnp.ones(1), scheme="smooth_muscl",
    )
    return result.state[2, 0]

def loss(log_rate):
    return .5 * ((reading(log_rate) - .20) / .01)**2

value, gradient = jax.jit(jax.value_and_grad(loss))(0.)
curvature = jax.hessian(loss)(0.)
assert jnp.all(jnp.isfinite(jnp.array([value, gradient, curvature])))
```

The smooth MUSCL reconstruction uses a regularized harmonic slope for jumps
with the same sign. It tapers to zero with two continuous derivatives
as either jump vanishes. The smoothing scale is $10^{-7}$ in flux per
unit Courant number. Much smaller jumps approach first-order transport.
Each stage starts from a common diffusion coefficient chosen by a smooth
maximum over the Fourier numbers with scale $10^{-7}$. Each cell allocates
half its available carrier to each face. A shared multiplier reduces the
flux correction before either neighbor can exhaust that allocation.

For `smooth_upwind2` the interior face correction starts at half the
upstream flux jump. It retains that value on resolved monotone ramps
with enough downstream headroom. A quintic limiter reduces the correction
to zero as either jump vanishes or the signs disagree. It uses the same
carrier constraint and fixed replay interface. Both methods use RK2.
The unlimited Crank–Nicolson stencil in the axial example is a separate
option.

The smoothness claim applies inside the feasible domain with fixed steps.
If replay fails, reject the evaluation. Refine the common schedule and
repeat the comparisons on it. Selecting a new pilot schedule during each
objective call can change the discrete objective. Chemical root failures
and changes in the observation model need their own checks. Compare the
fitted rates on finer grids even when the gradients agree.

Run `python -m examples.tcat.run --smooth --fit` to exercise a synthetic
inverse fit in dimensional and scaled coordinates.

Run `python -m examples.tcat.adaptive` with the TCAT example dependencies
to compare two reconstructions on the same synthetic bed. This is a forward
comparison. The existing example fit keeps its static transport schedule.

## Refine the spatial mesh separately

`cx.refine_mesh(solve, observe, grid=nodes, atol=...)` bisects the entire
one-dimensional grid. The supplied `solve(nodes)` rebuilds the spatial
operators and returns a candidate or `None` on numerical rejection.
`observe(candidate, original_indices)` returns the same quantities on
each grid. Use the indices to restrict node fields to shared locations.
For cell averages use a conservative restriction supplied by the application.
Hold the physical forcing and time discretization fixed for this comparison.
Then repeat the time check on the chosen mesh.

## Test chemical reductions

`cx.select_partition` compares candidate quasi-equilibrium (QE) reactions
and quasi-steady-state (QSS) species with the finite-rate trajectory on
a supplied, previously resolved grid. Pass a species-by-reaction matrix,
directional rate function, initial species state and parameters. Supply
`grid`, a positive forcing `horizon`, observable `atol` and a `screen`
dictionary containing the thresholds for `make_partition_screen`.
The default tests single constraints. To test combinations supply
`candidates=[((2,), (0,))]` for QSS species 2 and QE reaction 0.
Indices start at zero. Initial algebraic states must be consistent.

A candidate must pass every local screen and a full reduced solve.
Compare species or supply `observe(times, species, parameters)` to compare
a specific prediction. Accepted partitions are ranked by number of
eliminated differential coordinates, then by the normalized change.
Inspect `trials` for rejection reasons and the first failed sample, when
applicable. If none qualifies, `selected` is `None` and `partition` is the
finite-rate model. Use `partition.problem` with the fixed solver and
`partition.species_states(result.states)` to restore species order.
Validate the choice over the intended parameter range before using it in
a fit. Species agreement alone cannot establish directional extent accuracy.

## Choose a tolerance from the experiment

Use [measurement-based refinement](measurements.md) to check a physical
acquisition schedule, uncertainty across the whole record, and the effect
of a refit on a chosen scalar target. Keep a separate budget for the number
of attempted transport stages. For example, a half-step capped at 1/640
of its duration requires at least 640 accepted substeps. The TCAT example
accepts `transport_budget` on its adaptive path to allow room for retries.
