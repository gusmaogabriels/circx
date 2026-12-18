# Hybrid Optax and Newton fits

Enable 64-bit JAX before constructing inputs. The default
`optimizer="hybrid"` combines Optax L-BFGS and JAX Newton. Choose
`optimizer="newton"` for a local Newton solve. For compatibility,
`compiled=True` without an explicit optimizer selects Newton.
Both optimizers run on device inside each solve. Python controls
candidate selection and verifies rank, uncertainty, physical evidence and
the precision budget between solves.

Earlier versions used SciPy trust-exact by default. Remove
`optimizer="scipy"` from existing calls. Both current choices use the same
convergence and precision checks. The package includes Optax. JAX itself
depends on SciPy, and independent reference tests use SciPy directly.

## Refit a mechanism

From a checkout containing the [kinetic example](measurements.md#which-kinetic-steps-can-be-simplified-during-fitting),
with the matching package installed, run

```python
import jax
import circx as cx
from examples.inverse_reduction import inputs

jax.config.update("jax_enable_x64", True)
problem = inputs(automatic=True, prefill=True)
result = cx.fit_partitions(**problem, optimizer="hybrid",
                           score_tol=1e-7, maxiter=100)
print(result.pssh_species, result.equilibrium_reactions)
```

The prepared example selects intermediate 2 and reversible pair 0.
Supply `precision=` separately for an absolute physical precision requirement.
The [Gaussian provider](precision_provider.md) requires affine predictions
and targets and known calibrated noise. The kinetic example is nonlinear.

The warm start applies Optax's limited-memory inverse Hessian transformation
with five correction pairs, restarting after nonpositive secant curvature.
Backtracking halves rejected steps and requires a finite decrease satisfying
the Armijo condition. Each trial, accepted or rejected, consumes one proposal.
The warm start gets at most eight proposals and at most half the total budget.
The exact Newton solver uses what remains. A small warm-start score only
triggers the handoff. The same score, Newton decrement, positive curvature,
rank, grid and precision checks apply as for compiled Newton alone. A profile
keeps its anchored coordinate fixed throughout both stages. The first-order
phase can reach positive curvature from a poor start, but cannot guarantee it.

## Differentiate a local optimum

Use `hybrid_minimizer` to differentiate a smooth scalar loss with explicit
data. For example, an exponential observation has a positive target and
the optimum is the logarithm of the observation.

```python
import jax
import jax.numpy as jnp
import circx as cx

jax.config.update("jax_enable_x64", True)
def loss(q, data):
    return 0.5 * jnp.sum((jnp.exp(q) - data)**2)

fit = cx.hybrid_minimizer(loss)
q0, data = jnp.zeros(2), jnp.array([5., 2.])
q = fit(q0, data)
sensitivity = jax.jacrev(fit, argnums=1)(q0, data)
```

The expected Jacobian is diagonal with entries 0.2 and 0.5. For an interior
stationary solution with nonsingular positive Hessian, implicit differentiation gives

$$
H \, dq^* = -\partial_d(\nabla_q \mathcal L)\,dd .
$$

The rule supports first-order JVPs and VJPs of the fitted parameters with
respect to the data. Supply all differentiable inputs explicitly. The
initial guess selects a basin and has zero derivative inside that basin.
A failed fit returns NaNs. Check finiteness before using it. This rule
does not cover active bounds, rank changes, discrete model choices or basin
switches. The stand-alone minimizer checks stationarity and curvature.
Use the full partition workflow for profile and physical uncertainty checks.

## Benchmark

From the repository root with the test extra installed, run
`PYTHONPATH=. python benchmarks/inverse/optimizers.py --repeats 3`.
Each fresh CPU process fits three datasets on two grids, including a repeated
dataset. The driver rotates the method order, includes compilation time,
and checks selection decisions, estimates, covariance and profile penalties
against the first Newton run. Additional gradient tracing can make
the hybrid slower on short fits. Compare costs at the same precision and
include unsuccessful fits when evaluating a new application.
