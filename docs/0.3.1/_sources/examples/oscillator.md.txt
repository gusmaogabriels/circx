# A damped oscillator without chemistry

Displacement $x$ and velocity $v$ form the state of a damped mechanical system:

```{math}
:label: eq-oscillator-ode
\dot x=v,\qquad \dot v=-\omega_0^2x-2\gamma v.
```

Both states may be negative. This example has no species, stoichiometric
matrix, reaction rates or surface constraints. It uses exactly the same
general callback integration function as the gas-only reactor example.

```{literalinclude} ../../../examples/damped_oscillator.py
:language: python
```

Integrate the oscillator on a uniform time grid.

```python
import jax
import jax.numpy as jnp
from examples.damped_oscillator import simulate

jax.config.update("jax_enable_x64", True)
times = jnp.linspace(0.0, 4.0, 161)
initial = jnp.array([1.0, -0.2])
parameters = {"omega": jnp.array(1.3), "gamma": jnp.array(0.2)}
result = jax.jit(lambda p: simulate(
    times, initial, p, newton_iters=4,
    root_atol=2e-13, root_rtol=2e-13))(parameters)
# Inspect result.success and step_success before using result.states.
```

In consistent units, $\omega_0$ and $\gamma$ have inverse-time units. Position
and velocity have different units, so application tolerances may require a
separate scale for each state.

## Independent checks

For $0\leq\gamma<\omega_0$, let
$\omega_d=\sqrt{\omega_0^2-\gamma^2}$. The continuous displacement is

```{math}
:label: eq-oscillator-closed-form
x(t)=e^{-\gamma t}\left[x_0\cos(\omega_dt)
+\frac{v_0+\gamma x_0}{\omega_d}\sin(\omega_dt)\right].
```

Its derivative supplies the exact velocity. Separately, the backward-Euler
reference is the two-by-two linear recurrence

```{math}
:label: eq-oscillator-discrete
\mathbf y_{n+1}=(\mathbf I-h_n\mathbf A)^{-1}\mathbf y_n,
\qquad\mathbf A=\begin{bmatrix}0&1\\-\omega_0^2&-2\gamma\end{bmatrix}.
```

The tests use independent NumPy linear solves and an analytical derivative
recurrence to check every saved state and both parameter Jacobians. Additional
41/81/161-point grids check first-order convergence against the continuous
solution. They also verify that negative positions and velocities are accepted.

```sh
JAX_ENABLE_X64=1 pytest -q tests/test_damped_oscillator.py
```

This controls a linear mechanical ODE. It does not qualify arbitrary
constrained mechanics, higher-index DAEs or nonlinear model sensitivities.


## Validation result

Both tests passed using float64 on 18 November 2026. The largest
absolute discrepancy against the discrete reference was 1.11 × 10⁻¹⁶.
Forward- and reverse-AD parameter Jacobian discrepancies were at most
3.33 × 10⁻¹⁶ and 4.44 × 10⁻¹⁶ respectively.

The numerical control uses nondimensional position, velocity and time.
Maximum continuous-reference errors on the 41/81/161-point grids were
0.1625, 0.08729 and 0.04528. The approximately twofold reduction under each
halving of the step is a first-order convergence check. It does not mean the
continuous solution has machine-precision accuracy.

The complete two-test process took 6.77 seconds wall and 8.64 CPU-seconds,
with 344.0 MiB sampled peak RSS under a two-core affinity. This includes
compilation and testing overhead and is not a comparative performance result.
