# Choosing axial transport and derivative options

Choose the spatial operator, time integrator and parameter derivatives
separately. A small residual checks the equations on the chosen grid.
Refinement checks whether changing the grid alters a scientific result.

## Compact fluxes

Use `scheme="oweno3"` or `scheme="smooth_koren"` in
`circx.adaptive_transport` and `circx.replay_transport`. Both support
periodic flow and a prescribed inlet. They reconstruct a positive-flow
advective flux on uniform cells. They share the species and carrier limits
and the mirrored outlet of [WENO5-Z](adaptive.md#experimental-higher-order-axial-transport).
These are conservative flux differences. The implementation uses no
finite-element basis.

Let $a=f_i-f_{i-1}$, $b=f_{i+1}-f_i$ and $c=f_{i+2}-f_{i+1}$, where
$f$ denotes the dimensionless advective flux for one species. In smooth
regions both methods target the correction $(a+2b)/6$ to $f_i$.

- **OWENO3** requires at least four nodes, counting the inlet for open
  flow. The fourth point only enters the smoothness test. The code adapts
  equations 2.5–2.9 of [Baeza et al.](https://arxiv.org/abs/2402.02300).
  It divides the squared jumps by $a^2+b^2+c^2+10^{-16}$ and regularizes
  the two weight denominators with $2\times10^{-12}$ and $10^{-12}$.
  It favors the linear formula at a constant state. The paper's formal
  order result does not cover these choices, our boundaries or the coupled solver.
- **Smoothed Koren** uses three nodes. On an increasing ramp, the original
  [Koren limiter](https://ir.cwi.nl/pub/2269) selects the smallest of
  $a,b,(a+2b)/6$. The sign reverses for a decreasing ramp. CircX rounds
  each pairwise minimum down by
  $\max(0,\epsilon-|x-y|)^2/(4\epsilon)$, with $\epsilon=10^{-7}$
  in flux units. A one-sided cubic connects zero and the identity over
  that width. This makes the slope continuously differentiable while
  preserving its sign and bounds. Near flat extrema and on trace
  components the method can approach first-order donor transport.

The final safety limits remain piecewise differentiable. Test a finite
range of perturbations, including both signs, with the same subdivisions.
The [outlet benchmark](examples/outlet_sensitivity.md) compares readings
and sensitivities with a separately refined reference. The test
`tests/test_stencil_perturbation.py` follows a localized perturbation
at every node of a sharp front. A stable final outlet alone can miss
amplification inside the reactor.

For the direct compiler, pass `inventory_stencil="oweno3"` with
`scheme="inventory"` and a TCAT grid declaring `convection="upwind2"`
and `outlet="psu"`. A conflicting convection declaration raises an error.
The returned `integrate.contract["transport"]` records the actual stencil.
A compatible custom grid can declare a CircX stencil directly without an
override. The four additional [TCAT entry points](https://github.com/gusmaogabriels/circx/blob/v0.3.1/examples/tcat/README.md#use-the-installed-axial-solvers-with-tcat-fit-040)
are for finite kinetics. A quasi-equilibrium or pseudo-steady-state
hypothesis changes the model. Fit each declaration independently with
consistent initial states and the same observation operator.

## Joint residual and Jacobian

For a least-squares optimizer that usually asks for both quantities,
compile the residual and its parameter Jacobian together.

```python
import circx
import jax.numpy as jnp

def residual(p, t, observed, sigma):
    return (jnp.exp(-jnp.exp(p[0]) * t) - observed) / sigma

pair = circx.compile_residual_jacobian(residual)
t = jnp.array([0.0, 0.5, 1.0])
y = jnp.array([1.0, 0.6, 0.37])
sigma = jnp.full_like(t, 0.01)
r, J = pair(jnp.zeros(1), t, y, sigma)
fun, jac = pair.bind(t, y, sigma)
```

Use `mode="reverse"` for a model supporting reverse differentiation
when it has few outputs relative to its parameter count. Forward mode
is the default. Each bound host callback pair keeps one finite result
per thread at an identical parameter vector. Rebind for new data.
Use an independent primal function for a residual-only line search.
The joint call computes the Jacobian even if the optimizer discards it.

## Gas and surface block solves

A finite bed with local surface kinetics couples surface states only to
the gas at their own node. The Schur complement eliminates those blocks
inside a linear solve and recovers every surface update. The gas system
remains dense. This preserves surface storage, including the inlet
surface, and leaves the equations and state order unchanged.

For a full model constructed by `circx.mkm.reactors.tcat_full.build_full_model`,
use the following options with `circx.mkm.reactors.qb_ode.build_integrator`.

```python
layout = model.schur_layout()
options = dict(
    method="radau3", mode="embedded_radau", linear_solver="stage",
    newton_linear_layout=layout, newton_complex_mode="native",
    stage_ad="implicit", stage_jacobian="blocks",
    stage_linear_solve=layout.lift_stages(3).solve,
)
```

This setting targets the three-stage Radau method. Use the original
matrix to check the residual. Unexpected coupling, unsafe pivots and
large backward error trigger a dense fallback. Neither solver can
guarantee a reliable solution to a singular system. Compare the same
accepted time grid when checking a frozen-controller derivative.

## Validate physical states in adaptive integration

By default, `build_integrator` checks finite states and screens new
negative components. It evaluates the vector field on the corresponding
zero faces. It retries if the field points inwards or the departure
exceeds twice the estimated outward displacement over the step. This
can shorten steps for signed equations. For a nonnegative initial state
and an inward or tangent field on every face, the check preserves
nonnegativity at the tested points provided the face signs are evaluated
reliably. Cancellation in a user-supplied rate can change a computed
sign. Write the rates in a numerically stable form.

With autonomous three-stage Radau step doubling, the next step also
accounts for the diagonal loss rates of components that are draining.
A large diagonal near equilibrium alone does not force small steps.
When a much faster component is quiet within the local error scale,
the controller limits the relative change of resolved decays on grids
with interior readings. These estimates guide proposals. Retain separate
checks against time refinement for every requested output and sensitivity.
The dense Newton solve places columns for rows without off-diagonal
coupling last to reduce roundoff transfer from coupled equations.

When the physical domain is known, specify it with a pure scalar Boolean
predicate and `controller_ad="frozen"`. This replaces the default crossing
test. For example, use `admissible=lambda t, y: jnp.all(y >= 0)` when every
state is a concentration. Include site sums and carrier availability for
problems with those constraints. A generic signed equation can start below
zero or cross zero, so the solver cannot infer these constraints.

This checks the initial state, converged collocation stages, intermediate
endpoints of step doubling, the final proposed state and requested samples.
A failed trial is discarded before any output is saved. The solver retries
at a smaller step. Always require `finished` and the complete output count.
Newton iterates can leave the domain before the root is accepted.

For components starting at zero, positive stage slopes require a positive
source at a stage. The solver also rejects a one-signed nonzero update
from zero that rounds entirely to zero. If repeated retries exhaust the
step budget at extreme scales, change the physical units consistently
and convert the absolute tolerance with them.

On devices that round tiny values to zero the guard also checks for a lost
negative sign by scaling the stage calculation with a power of two. This
can cost extra steps. It leaves the physical state untouched. For extreme
tails verify the saved trajectory in independent coordinates. A stage check
does not bound the interpolating polynomial between samples or ensure that
the computed sensitivities have converged.

## Reproduce the timing and forcing checks

From a source checkout with test dependencies installed, run

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
python -m benchmarks.verification.adaptive.bed_timing
python -m benchmarks.verification.adaptive.refit_timing
python -m benchmarks.verification.adaptive.kvaerno_knots
```

On one CPU run with JAX 0.8.2, the 41-node synthetic bed took 33 ms for
a warm stage-dense trajectory and 43 ms with stage Schur. The corresponding
directional derivatives took 142 and 110 ms. The reverse passes took
139 and 110 ms. The Schur configuration also uses native complex
arithmetic. The comparison measures the combined choices. The separate
eight-node bounded synthetic fit took 116 ms with separate callbacks
and 87 ms with a joint evaluation. These medians depend on hardware,
compilation, model dimensions and the optimizer's call sequence.

[Diffrax documents](https://docs.kidger.site/diffrax/api/solvers/ode_solvers/#diffrax.Kvaerno5)
that Kvaerno5 can evaluate beyond the step endpoint. The scalar benchmark
uses an inlet ramp starting at a knot. A stage can see the upcoming ramp
even when the step ends exactly at the knot. Restarting with forcing
defined separately for each segment prevents that early response in the
example. Test the physical continuation and convergence for each input.
This control does not address spatial undershoots or guarantee positivity
of dense interpolation.
