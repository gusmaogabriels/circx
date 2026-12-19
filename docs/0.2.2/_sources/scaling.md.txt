# Scaling equations and parameters

Choose units from the physical problem, then check how the resulting
coordinates affect the numerical solve. A change of time unit multiplies
all kinetic frequencies by the same factor. Their ratio stays fixed.

## Choose independent reference quantities

For transport over length $L$ at speed $u>0$, set the transit time to
$L/u$. This gives one unit of distance and one unit of time per transit.
With the optional `units` extra, compute the Buckingham Π groups from the
length and time exponents of each quantity.

```python
from circx.units import pi_basis

dims = {"L": (1, 0), "u": (1, -1), "t": (0, 1), "D": (2, -1)}
groups = pi_basis(dims, dims, repeating=["L", "u"])["groups"]
assert groups == [{"t": 1, "L": -1, "u": 1}, {"D": 1, "L": -1, "u": -1}]
```

The groups are $tu/L$ and $D/(uL)$. For stagnant diffusion with $D>0$,
choose $L$ and $D$ to obtain $tD/L^2$. Several independent bases are
possible. Dimensional analysis alone cannot rank their numerical accuracy.

## Solve in scaled coordinates

Use a positive reference for each unknown and each residual row. The
solver evaluates the original equations and admissibility rule in physical
units. It divides the residual and its tolerance by the same row reference
and checks the final residual again in physical units.

```python
import jax
import jax.numpy as jnp
from circx.core.solvers.scaled_root import scaled_feasible_root

jax.config.update("jax_enable_x64", True)
root = scaled_feasible_root(
    lambda x: jnp.array([x[0] ** 2 - 4e12, x[1] - 1e-12 * x[0]]),
    jnp.array([1e6, 0.0]), [0.01, 1e-19], lambda x: jnp.all(x >= 0),
    state_scales=[1e6, 1e-6], row_scales=[1e12, 1e-6], iterations=10,
)
assert jnp.allclose(root, jnp.array([2e6, 2e-6]), rtol=1e-12, atol=0)
```

The two unknowns differ by twelve orders of magnitude. Both scaled values
are two at the solution. Keep the scales fixed during differentiation.
Invalid scales and failed roots return NaNs. The callbacks must handle
rejected trial points. Use independent checks for conditioning, conservation
and sensitivity accuracy.

For a coupled inventory, `build_declared_node` in
`circx.core.solvers.declared_node` accepts the same two optional keywords.
Order state scales by gas, surface and equilibrium extent, and row scales
by gas balance, surface balance and constraint. Use `gas_mode="finite"`
for a finite inventory or `gas_mode="prescribed"` for a reservoir.
The model supplies its own rates, stoichiometry, admissibility and constraints.
Omitting both scales retains the original solve.

## Center the temperature dependence

For an Arrhenius law, the offset is the log rate relative to a fixed rate
unit at the reference temperature. The barrier coordinate is the activation
energy divided by the gas constant and the reference temperature.

```python
import numpy as np
from circx.mkm.scaling import centered_log_rate, reference_temperature, reversible_pair

temperatures = np.array([350., 400., 450.])
reference = reference_temperature(temperatures)
barrier = 60000. / (8.314 * reference)
log_rate = centered_log_rate(np.log(12.), barrier, temperatures, reference)
forward, reverse = reversible_pair(log_rate, np.log(2.))
assert np.allclose(forward / reverse, 2.)
```

The harmonic mean centers the inverse temperatures for equal weights.
Use the appropriate equilibrium constant at each temperature and consistent
standard states. Exponentiation still requires representable coefficients.
Check conditioning and fit accuracy on the actual observations.
