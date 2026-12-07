# Transient catalytic bed

A feed pulse enters a four-cell bed. Three mobile gases couple to four adsorbate
coverages per cell through five reversible elementary reactions. The gas flows
by upwind advection and dispersion. Surface coverages evolve in time. The case
uses dimensionless synthetic rates and transport settings. The mechanism follows
the five-step CO oxidation network in Weber et al., Table 1.
[Weber et al.](https://doi.org/10.21203/rs.3.rs-9171848/v1)

CIRCX advances the 28-state method-of-lines system by backward Euler. DiscOpt
transcribes the same balances for Pounce to solve simultaneously over space
and time. The reference implements reaction and transport separately and
integrates with SciPy Radau and BDF. All four time refinements use the same
spatial grid. Checks cover the full histories, carbon and oxygen balances,
site feasibility and the outlet CO₂ trajectory error. At 32 steps the comparison also
checks the observed likelihood Hessian and Gauss–Newton matrix for all ten
directional log rates. The matched-model test isolates errors in solving and
differentiating the discrete equations. Comparison with the continuous-time
reference measures time-discretization error.

From the release checkout with the wheel and benchmark dependencies installed,
run the following commands on a Linux CPU.

```sh
python benchmarks/release/pulsed_co/run.py --output qualification/pulsed-co
python benchmarks/release/pulsed_co/report.py --results qualification/pulsed-co
JAX_DISABLE_JIT=1 JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/release/pulsed_co/no_jit.py --output qualification/pulsed-co
```

The compiled measurements record the first call and five warmed replicates.
The uncompiled run records first and second forward calls for the 16-step
trajectory. Performance measurements are descriptive. Accuracy and
conservation determine whether the comparison passes.

Run `python benchmarks/release/pulsed_co/spatial_refinement.py --output qualification/pulsed-co/axial-grid`
from the repository root with the wheel installed. The independent Radau and BDF
references use 4, 8, 16, 32 and 64 axial cells. The installed CIRCX solver uses
4, 8 and 16 cells with separate 512- and 1024-step time refinements.
