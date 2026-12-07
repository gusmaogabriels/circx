# Release benchmark

Run the same equations from the same initial state, in float64 on the CPU, and score every reported component at every requested output coordinate. The fine setting must satisfy a predeclared error budget for each component. A coarse and a fine run provide two work–precision measurements. Wall time is descriptive on shared runners.

| Case | CIRCX execution path | External implementations | Reference |
|---|---|---|---|
| Stiff consecutive reactions, rates 1000 and 1 | Adaptive three-stage Radau IIA in the CIRCX ODE kernel | SciPy Radau and BDF, Diffrax Kvaerno5 | Analytical concentrations, including transient intermediate and mass balance |
| Heat equation after spatial discretization, 16 interior nodes | Same CIRCX kernel, all spatial states | Same three methods | Two eigenmodes of the discrete Dirichlet Laplacian at 64 times. This checks time integration on a fixed mesh |
| Robertson kinetics through time 100 | Same CIRCX kernel, all three species | Same three methods | Independent LSODA trajectory. Tightening its tolerances must change the reference by less than 1% of the scoring budget. Includes trace species and mass balance |
| Langmuir PFR with a surface balance and a site balance | Package entry point `circx.solve`, including surface reconstruction on the requested loading grid | SUNDIALS IDA on the index-one residual. SciPy Radau, BDF and Diffrax Kvaerno5 on the analytically reduced equation | Exact separable loading equation, independently inverted at each output. Score both gas species, both surface occupancies, site closure and surface-balance defect |

For each component, divide the absolute error by `abs_budget[i] + rel_budget * abs(reference[i])`. The maximum across the entire trajectory must be at most one at the fine setting. The cases specify absolute budgets for trace species. Independently require every timestamp, a finite output, physical lower bounds and the specified conservation or algebraic residuals. Missing dependencies, early termination and nonfinite solutions fail the comparison. The PFR records its step cap separately from the adaptive ODE tolerances.

Run from the development checkout on Linux with Python 3.12:

```sh
python -m pip install '.[test]' -c requirements/validation.txt scikit-sundae==1.2.0
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m benchmarks.release.run --sweep --output results.json
```

The JSON records the source revision, backend, versions, tolerance settings, reference check, error, minimum, constraint defects, solver-specific work, first-call time and time for a repeated call. Each timing includes returning all requested arrays to the host. Reference construction and scoring are outside the timings. The first call includes setup and any JIT compilation incurred in the process. A single repeat is a diagnostic measurement. A speed ranking requires multiple isolated repeats at comparable **measured error**, with controlled hardware and thread counts. The individual driver names and their differing formulations are part of every comparison.

## Upstream examples

A separate Linux job installs Pounce 0.17.0 and DiscOpt 0.12.0. The drivers implement the published equations in CIRCX and exercise the upstream Python packages directly.

| Example | Comparison and acceptance test |
|---|---|
| [Pounce conserved Robertson DAE](https://github.com/jkitchin/pounce/blob/dc2430e46a15d2168df7602230094ac4b52d9c30/python/tests/test_dae.py) | Pounce solves two differential equations plus the algebraic mass balance. CIRCX integrates the equivalent three-species ODE. Compare all three concentrations, including the trace intermediate, against tolerance-refined LSODA at 97 times through 10,000. Require mass closure below `1e-12` at the upstream Pounce setting. |
| [DiscOpt Dirichlet heat equation](https://github.com/jkitchin/discopt/blob/8c13df859b84d8d0ddef45e7d989a02ce76002fb/python/tests/test_dae_fd_mol.py) | Five interior points, diffusivity 0.1 and initial sine profile. Check the entire DiscOpt field against the exact backward-Euler solution on each mesh. Refining from 5 to 10 to 20 time steps must give observed order between 0.85 and 1.15 against the exact semidiscrete solution. Score CIRCX at the same points against that continuous-time solution. |

To reproduce the upstream comparisons:

```sh
python -m pip install . -c requirements/validation.txt pounce-solver==0.17.0 discopt==0.12.0
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m benchmarks.release.upstream --output upstream.json
```

Method references: [SciML work–precision benchmarks](https://docs.sciml.ai/SciMLBenchmarksOutput/stable/), [SciPy stiff methods](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html), [Diffrax stiff solver guidance](https://docs.kidger.site/diffrax/usage/how-to-choose-a-solver/), [SUNDIALS IDA](https://sundials.readthedocs.io/en/latest/ida/).

The [pulsed CO oxidation comparison](pulsed_co/README.md) exercises a transient catalytic bed with both gas and surface dynamics. Its release workflow compares the installed CIRCX wheel with DiscOpt/Pounce on four time grids, checks derivatives against a separate implementation, and measures a complete forward trajectory with JAX JIT disabled.
