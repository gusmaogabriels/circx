# Exact species lumping

Consider two isomers A and B that interconvert and both produce P at
the same first-order frequency $k$. An instrument measures twice the
total isomer inventory and the product inventory. The sums $z=(A+B,P)$
obey

$$
\frac{d}{dt}(A+B)=-k(A+B),\qquad \frac{dP}{dt}=k(A+B).
$$

These equations hold for any initial split of A and B, even during
startup. The exchange frequencies can be slow or fast. A detector that
resolves A would change the allowable groups.

## Define and solve the reduced problem

Use amounts in common units, or concentrations at a common fixed
volume. Each edge gives the source species, destination species and
rate index, starting at zero. Edge $(i,j,r)$ transfers inventory at
rate $k_r y_i$. Repeated edges contribute repeatedly. Give two edges
the same rate index only if they share a coefficient throughout the
fit. Give distinct indices to parameters that happen to coincide at
one point.

```python
import jax
import jax.numpy as jnp
import circx as cx

jax.config.update("jax_enable_x64", True)
edges = [(0, 1, 0), (1, 0, 1), (0, 2, 2), (1, 2, 2)]
observation = [[2., 2., 0.], [0., 0., 1.]]
model = cx.lump_unimolecular(edges, observation)
assert model.groups == ((0, 1), (2,))
assert model.inactive_rates == (0, 1)

initial = model.aggregate(jnp.array([0.7, 0.2, 0.1]))
problem = cx.ODEProblem(model.rhs, initial)
times = jnp.linspace(0., 1., 17)

@jax.jit
def predict(k):
    result = cx.simulate(problem, k, grid=times, method=cx.BackwardEuler())
    return model.observe(result.states), result.success

rates = jnp.array([2000., 3000., 1.3])
signals, success = predict(rates)
assert bool(success)
gradient = jax.grad(lambda k: predict(k)[0][-1, 1])(rates)
```

Build the partition outside JIT. Supply a finite nonnegative initial
inventory and rate vector in the original order. Use the same floating
dtype for group states and rates. Negative or nonfinite rates produce
an invalid field. Check solver success before interpreting derivatives.
The solver still incurs integration error. Refine the time grid for the
intended comparison.

## What the partition protects

For full linear dynamics $y'=A(k)y$ and detector matrix $C$, let $L$
sum each group. The algorithm constructs a reduced generator $B(k)$
and detector $D$ satisfying

$$
LA(k)=B(k)L,\qquad C=DL.
$$

First group species with identical detector columns. Within each group
count outgoing transfers per rate index and destination group for each
member. Ignore transfers internal to the group because they cancel in
its sum. Split groups with unequal counts, then repeat until stable.
This terminates because each split increases the number of groups.
At termination the external flux from a group is the flux of one
representative applied to the whole group inventory. Each retained
transfer contributes opposite increments, conserving the total.
To check a specific partition, supply `groups=[(0, 1), (2,)]`.
Any violation raises an error. The supplied group order fixes the
reduced state order.

The identities hold for every rate vector with the declared ties.
Consequently the protected signals and their parameter derivatives
agree in exact arithmetic. The tests in `tests/test_lumping.py`
compare backward Euler histories against an independent dense solve
and check derivatives through second order against the discrete
solution.

Internal rate indices in `inactive_rates` disappear from the reduced
field. In this example their likelihood sensitivities vanish if the
initial state, observation and noise law are fixed. Fitting these
indices independently would leave null directions. Other rate
combinations can also be unidentifiable. Check the information rank
for the actual experiment.

This interface covers closed, linear, one-to-one conversions. It
preserves only the supplied channels and group sums. Include any
additional fixed linear readout to protect its information. A varying
calibration may act on the protected channels afterwards. Individual
species inside a group, microscopic exchange extents, external
transport, nonlinear reactions and coverage-dependent rates require
separate analysis. For approximate QE and PSSH candidates see
[measurement and reduction checks](measurements.md).
