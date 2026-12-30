# Solve your first ODE

Start with a quantity that decays at a rate proportional to its current value.
With $y(0)=1$ and $dy/dt=-y$, the exact solution is $y(t)=e^{-t}$. That gives
you a number to check after your first solve.

## Install circx

In a Python 3.11 or newer environment, install the release used in this manual.

```sh
python -m pip install circx==0.3.0
circx --version
```

The version command prints `0.3.0`.

CircX requires JAX and jaxlib 0.8.2 or newer. Let the
installer select a compatible pair for your Python version. For repeatable
numerical comparisons, use the exact dependency versions from the original
run. The [validation guide](verification.md) describes both checks.

## Run the model

Save the following as `decay.py` and run `python decay.py`.

```python
import jax
import jax.numpy as jnp
import circx as crx

jax.config.update("jax_enable_x64", True)


def decay(time, state, rate):
    return -rate * state


problem = crx.ODEProblem(rhs=decay, initial=jnp.array([1.0]))
times = jnp.linspace(0.0, 1.0, 11)
result = crx.simulate(problem, jnp.array(1.0), grid=times)

assert result.success
print(f"y(1) = {float(result.states[-1, 0]):.6f}")
```

The script prints the endpoint.

```text
y(1) = 0.385543
```

## Check the result

The 11 grid points give 10 backward-Euler steps of size $h=0.1$.
Each step divides the previous value by $1+h$, giving
$y_{10}=(1.1)^{-10}$. The exact endpoint is $e^{-1}\approx 0.367879$.

Change the number of grid points from `11` to `21` and rerun the script.
The endpoint moves to `0.376889`. Refining the grid reduces the
time-discretization error. The root tolerances control how closely the solver
satisfies each implicit step.

```{raw} html
<figure id="decay-refinement" class="decay-explorer" hidden>
  <figcaption><strong>Time-step refinement</strong><br>
    The browser evaluates the backward-Euler recurrence above. Run the Python example to compute the trajectory with JAX.
    Time and state are dimensionless.
  </figcaption>
  <label for="decay-steps">Number of steps</label>
  <select id="decay-steps">
    <option>1</option><option>2</option><option>5</option>
    <option selected>10</option><option>20</option><option>40</option>
  </select>
  <div class="decay-legend">
    <span><i class="decay-key-exact" aria-hidden="true"></i>Exact solution</span>
    <span><i class="decay-key-nodes" aria-hidden="true"></i>Backward-Euler nodes</span>
  </div>
  <svg class="decay-plot" role="img" aria-labelledby="decay-plot-title decay-plot-description">
    <title id="decay-plot-title">First-order decay from time zero to one</title>
    <desc id="decay-plot-description">Both series start at one. The discrete solution decays more slowly and approaches the exact curve as the step size decreases.</desc>
    <g class="decay-series"></g>
  </svg>
  <output for="decay-steps" aria-live="polite" aria-atomic="true" class="decay-result"></output>
</figure>
```

(a-usable-interface-today)=
(which-interface-is-which)=
## Use the solver with your own model

| Part of the call | What to supply or check |
|---|---|
| `rhs(time, state, parameters)` | A pure JAX function returning the state's shape and floating dtype. |
| `initial` | A nonempty, flat vector of real floating-point values. |
| `parameters` | A JAX array or a PyTree of real arrays, such as a dictionary of rate constants. |
| `grid` | Strictly increasing times. Each adjacent pair defines one backward-Euler step. |
| `admissible` | An optional callback on `ODEProblem` that returns a single Boolean for the model's domain. Signed states are allowed by default. |
| `result` | Check `success` before using or differentiating the trajectory. On failure, `step_success` identifies accepted samples. The failed endpoint and subsequent rows of `states` contain NaNs. |

The [oscillator](examples/oscillator.md) and [gas-phase reactor](examples/gas_phase.md)
examples show the underlying `finite_rate_integrate` callback interface. For a
model with algebraic constraints, see the [Python interface](interface.md) for
`DAEProblem` and consistent initial states. The specialized `circx.solve` entry
point handles plug-flow reactors with pseudo-steady-state surface species.
