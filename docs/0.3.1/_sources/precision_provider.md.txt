# Simultaneous precision for calibrated affine fits

Use `circx.GaussianPrecision` as the `precision` argument to
[`fit_partitions`](measurements.md#protecting-physical-target-precision)
when the observation means and target functions are affine in **all** fit
coordinates. The provider computes statistical half-widths from each actual
fine-grid fit, including uncertainty from fitted nuisance parameters. The
experimenter specifies the physical precision goal, family error probability,
and bounds on numerical and common-parameter errors.

## When the calculation applies

- Assume independent Gaussian measurement rows with the same known, calibrated
  channel covariance in the full and reduced fits. Channels may be correlated.
- Require a correct finite reference, a fixed design, and unconstrained,
  full-rank affine estimation. Include every fitted offset or other nuisance
  coordinate. A gain multiplied by another unknown is generally nonlinear.
- Before seeing the data, count all possible fine-grid estimators across the
  datasets, partitions and designs covered by one simultaneous statement.
  Include the full model. Use an upper bound for `family_size` when necessary.
  Counting just the accepted models can understate uncertainty.
- For fitted noise, nonlinear kinetics, nonlinear transformations of targets,
  or a data-dependent family without a prespecified envelope, use a custom
  calibrated `PrecisionBudget` callback. The caller attests the assumptions
  with `calibrated_affine=True`. Agreement of the observed and expected
  covariances alone cannot establish them.

For $d$ physical targets and $m$ possible fits, let $V$ be the expected
physical covariance of one fit. Each estimator has simultaneous half-widths

$$
h_i = -\Phi^{-1}\left(\frac{\alpha}{2md}\right)\sqrt{V_{ii}}.
$$

The union bound gives at least $1-\alpha$ simultaneous coverage **around
each estimator's own expectation**. The estimates may be dependent. A
reduced estimator can be biased for the full physical target. The precision
check therefore reserves the larger of the two statistical half-widths and
a numerical allowance, and checks both the common-parameter shift and the
actual refit shift relative to the original finite fit.

## Example with a nuisance offset

Suppose a signal and a blank have independent Gaussian noise with standard
deviation 0.1. The finite model predicts $(2x+b,b)$ and the candidate
predicts $(1.998x+b+0.01,b)$, with both amplitude $x$ and offset $b$ fitted.
Subtracting the blank gives variance 0.02. Protect $x$ across three datasets
and two models, with target half-width 0.1915. The numerical allowance of
0.001 is illustrative. Supply a justified bound in a real experiment.

```python
import circx as cx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

def bounds(data, reference, fits, species, reactions):
    # Equivalent amplitude shift from a common x over its finite interval.
    x = reference[-1].targets[0]
    h = float(provider.half_widths(reference[-1].expected)[0])
    common = (abs(0.002 * x - 0.01) + 0.002 * h) / 1.998
    return [common], [0.001]

provider = cx.GaussianPrecision(
    requested=[0.1915], alpha=0.05, family_size=6,
    calibrated_affine=True, bounds=bounds,
)

# Width computed from a covariance in physical units.
width = provider.half_widths(jnp.array([[0.02 / 1.998**2]]))
```

Pass `precision=provider` in the fit. In the
[complete batch example](https://github.com/gusmaogabriels/circx/blob/main/tests/test_precision_provider.py),
the reduced half-width is about 0.18674. This leaves about 0.00376 for the
larger shift. The candidate passes at a fitted finite amplitude of 2 and
fails at 0.5. Returning `None` when evidence is unavailable blocks the
proposal. With multiple partitions, use the supplied indices to compute
bounds specific to each joint proposal.

`half_widths` supports JIT, forward and reverse autodiff on float64 physical
covariances with positive diagonal entries. Discrete selection and exact
budget comparisons run on the host. Include rounding and discretization
allowances in the supplied numerical bound when they can affect a decision.
