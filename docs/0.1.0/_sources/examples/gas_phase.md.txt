# Gas-only batch and CSTR example

This example uses the same homogeneous reversible reaction in two well-mixed balances:

```{math}
:label: eq-gas-example-mechanism
A\rightleftharpoons B,\quad
\mathbf M=\begin{bmatrix}-1&1\\1&-1\end{bmatrix},\quad
\mathbf r=\begin{bmatrix}k_1c_A\\k_2c_B\end{bmatrix}.
```

There are two gas states and two directional rates. No surface, site balance or PSSH calculation is present. The source is $\mathbf M\mathbf r$. A CSTR adds dilution $d(\mathbf c^{\rm in}-\mathbf c)$ with $d=Q/V$.

## circx integration path

The example supplies an RHS to `finite_rate_integrate`. The integrator advances every concentration as a dynamic state and returns the complete history and root diagnostics. It uses first-order backward Euler on a supplied time grid.

```{literalinclude} ../../../examples/gas_phase_reactors.py
:language: python
```

For a CSTR with a constant inlet, compile the forward solve with JAX.

```python
import jax
import jax.numpy as jnp
from examples.gas_phase_reactors import simulate

jax.config.update("jax_enable_x64", True)
p = {"k": jnp.array([0.7, 0.2]),
     "dilution": jnp.array(0.4),
     "inlet": jnp.array([0.4, 0.6])}
times = jnp.linspace(0.0, 2.0, 81)
initial = jnp.array([0.8, 0.2])
result = jax.jit(lambda parameters: simulate(
    "cstr", times, initial, parameters,
    newton_iters=4, root_atol=2e-13, root_rtol=2e-13))(p)
# Check result.success and result.step_success before using result.states.
```

The phase-independent integration interface already accepts these callbacks. The specialized legacy `cstr` wrapper is a different entry point and calls a surface PSSH routine. Do not infer interchangeability from the reactor's name.

## Known trajectory and validation target

For $c_A+c_B=1$ initially and in the inlet, define

```{math}
:label: eq-gas-example-truth
\lambda=k_1+k_2+d,\qquad c_{A,\infty}=\frac{k_2+d\,c_A^{\rm in}}{\lambda},
\qquad
c_A(t)=c_{A,\infty}+(c_A(0)-c_{A,\infty})e^{-\lambda t}.
```

Then $c_B=1-c_A$. Set $d=0$ for batch. The independent discrete reference is

```{math}
:label: eq-gas-example-be
c_{A,n}=c_{A,\infty}+(c_{A,0}-c_{A,\infty})
\prod_{j=1}^{n}(1+\lambda\Delta t_j)^{-1}.
```

The tests compare every saved state and the full parameter Jacobian with this expression and its analytical derivatives. Separate time-refinement checks compare with the continuous trajectory. Matching the discrete reference alone does not remove backward Euler's time-discretization error.

Run the trajectory and derivative checks from the repository root.

```sh
JAX_ENABLE_X64=1 pytest -q tests/test_gas_phase_reactors.py
```

These are linear gas-phase controls. They do not establish the accuracy of arbitrary nonlinear kinetics, PDE meshes or algebraic surface reductions.


## Validated reference results

The six reference tests passed on 18 November 2026 with JAX float64 and a JIT-compiled forward solve. The errors below cover every saved time point.

| Control | Batch | CSTR |
|---|---:|---:|
| Maximum absolute state error against analytical backward Euler | 1.11 × 10⁻¹⁶ | 2.22 × 10⁻¹⁶ |
| Maximum absolute forward-AD Jacobian error against analytical derivatives | 1.11 × 10⁻¹⁶ | 9.71 × 10⁻¹⁷ |
| Maximum absolute reverse-AD Jacobian error against analytical derivatives | 1.11 × 10⁻¹⁶ | 1.11 × 10⁻¹⁶ |
| Maximum absolute continuous-trajectory error, 21 time points | 0.009219 | 0.011877 |
| Maximum absolute continuous-trajectory error, 41 time points | 0.004694 | 0.006089 |
| Maximum absolute continuous-trajectory error, 81 time points | 0.002369 | 0.003085 |

The continuous-reference checks use the example parameters above over $0\leq t\leq2$. Halving the time step approximately halves the error, as expected for backward Euler. The near-machine-precision discrete comparisons do **not** mean the continuous solution has that accuracy. Zero-flow CSTR/batch equivalence and the no-reaction/no-flow trajectory also passed.

The complete test process took 65.4 seconds wall time and 82.7 CPU-seconds, including compilation and test overhead, with 530.4 MiB peak RSS and a two-core affinity. This is a verification-run cost, not a solver performance comparison. No Hessian or inverse-fit claim follows from these tests.
