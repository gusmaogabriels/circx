# Inverse fitting benchmarks

Use an installed wheel and run these commands at the checkout root.
Only the timing driver imports the example from the checkout.

```sh
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/inverse/scaling.py > scaling.jsonl
python benchmarks/inverse/coverage.py > coverage.json
PYTHONPATH=. python benchmarks/inverse/replay.py > replay.jsonl
```

- **Scaling** fits synthetic batch and steady stirred-tank conversions with a
  common physical stopping rule. Compare estimates, held-out predictions,
  covariance and objective first, then iteration counts. A single-temperature
  fit cannot separate activation enthalpy from activation entropy. The
  shared noise pattern isolates coordinate changes.
- **Coverage** fits an exponential decay, gain and noise level together.
  Compare intervals from observed curvature, expected information, likelihood
  profiles and a parametric bootstrap. Inspect boundary counts alongside
  hits per attempted fit. This benchmark fixes the model before fitting.
- **Replay** compares early rejection with attempting every refit in the
  same greedy order. It checks the accepted sequence and fitted physical
  targets. A refit attempt may fail partway. Each process builds fresh
  models and includes compilation. Repeat timings can include recompilation.
  The comparison does not enumerate every possible partition.

For a short smoke run use `--trials 100 --draws 99` for coverage and
`--repeats 1` for replay. Record CPU, library versions and thread counts
before comparing wall times. These experiments use synthetic observations.

The pinned [Lean checks](../verification/extent_reduction/check.sh) include
[conditional bounds](../verification/extent_reduction/InverseBounds.lean).
Those bounds assume common norms, specified domains and inequalities on
the functions. Sampled comparisons do not prove the assumptions globally.

## When does a fast step still matter?

Run `python benchmarks/inverse/fast_limits.py` with the same wheel.
The script compares full and reduced trajectories, checks balances and
independent formulas on 128 and 512 backward Euler steps, and compares
the final product measurement with the exact continuous solution.

Let time run from 0 to 1 in units of the experiment duration T. Amounts
are divided by the total feed during T. The dimensionless group x = λT
counts relaxation times.

- **Quasi-equilibrium (QE)** constrains A ⇌ B to equal populations. Both
  directions have rate constant λ/2. Feeding equal amounts to both pools
  preserves equilibrium exactly. Feeding only A gives a final excess of
  B in the reduced solution equal to (1 − exp(−x)) / (2x).
- **Pseudo-steady state (PSSH)** neglects storage in I for I → P with
  rate constant λ. A constant feed and the matching steady initial I
  give identical histories. Starting empty and feeding I at dimensionless
  rate 2t gives a final product excess of 2(x − 1 + exp(−x)) / x².
  This excess is the inventory omitted from the product balance.

The two prepared controls match at every output to absolute tolerance
10⁻¹⁰. For each transient the table gives the absolute final discrepancy
in units of one measurement standard deviation (SD).

| x | QE at SD 0.01 | PSSH at SD 0.01 | QE at SD 0.0001 | PSSH at SD 0.0001 |
|---:|---:|---:|---:|---:|
| 1 | 31.606 | 73.576 | 3160.6 | 7357.6 |
| 10 | 5.000 | 18.000 | 499.98 | 1800.0 |
| 100 | 0.500 | 1.980 | 50 | 198 |
| 1000 | 0.050 | 0.1998 | 5 | 19.98 |

At the illustrative allowance of 0.25 SD per reading, only the two
coarser measurements at x = 1000 pass. That could be a relaxation rate
of 1000 per second over one second. A more precise sensor resolves the
error even then. These are synthetic endpoint checks. Before reducing a
fit, also test sensitivity to each rate of interest, the time series,
refitted parameters and predictions under independent conditions.
