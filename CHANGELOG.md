# Changelog

## 0.3.1

- Correct finite variance estimates for targets that depend on unobserved parameter combinations. A small projection error after rescaling can no longer override the new [row-space check](docs/source/measurements.md#checking-rank-deficient-fits). All four uncertainty methods use the check. Existing full-rank calls and the public signature are unchanged.
- Explain how to supply exact cancellations in target derivatives, account for correlated measurements and check a reduction at the observation times and exposures of interest.

[Compare changes since 0.3.0](https://github.com/gusmaogabriels/circx/compare/v0.3.0...v0.3.1)

## 0.3.0

- Check stiff finite gas and surface steps using coupled two-word reaction extents in x64. The [reaction certificate](docs/source/interface.md#stiff-finite-inventory-steps) includes the low word. Saved transport fields remain float64.

- Preserve small vacancies when counting occupied sites in `RouteMassAction`. The domain check and reaction rates use the same compensated calculation. Reject ambiguous site limits when subnormal inputs could fill the pool.
- Add a [release check for the standalone MCP](CONTRIBUTING.md#synchronize-the-standalone-mcp) and [version guidance for MCP clients](docs/source/agents.md#check-the-solver-version). Service deployment stays separate from package installation.
- Require finite nonnegative species by default in chemical partitions and their local screening. Explicit domain predicates can describe signed coordinates. Mass-action site and species checks remain mandatory.
- Use the same equilibrium reconstruction for domain checks and reported species. Preserve initial zeros and resolve small inventories after depletion.
- Improve autonomous Radau step doubling near depletion. The dense Newton solver reorders independent columns to reduce spurious transfer. The next step can shrink to protect observations during slow decay.

- Screen new negative components in adaptive implicit integration. Check collocation stages, intermediate endpoints and requested samples before accepting a step. An explicit physical predicate takes precedence over the default boundary checks.
- Limit the default adaptive plug-flow step using the local curvature of gas flows along the surface constraint. This can increase step counts. Fixed step sizes and explicit error controllers keep their existing error policies.
- Fix plug-flow sensitivities with `freeze_tau=True` and gas, coverage or combined error control. Predictor steps now stay fixed during differentiation after a retry or a change in the step cap.
- Add [optional internal scaling](docs/source/interface.md#optional-scaling-of-coupled-solves) to coupled backward Euler solves. Use `BackwardEuler(scaling="auto")` or supply state and residual scales. The default keeps the existing solve. Acceptance still uses physical residual tolerances.
- Add [algebraic elimination for mass action](docs/source/interface.md#automatic-elimination-for-mass-action) through `RouteMassAction`. Supported constraints can use a smaller solve. The coupled equations remain the fallback.
- Allow [reactor-specific checks](docs/source/spatial_discovery.md#require-evidence-from-a-reactor-experiment) after each proposed partition is refitted. Missing or failing evidence blocks its acceptance. Allow auditing early rejections against the complete search.
- Add [nonlinear uncertainty bounds](docs/source/measurements.md#nonlinear-uncertainty-bounds) for calibrated Gaussian measurements with supplied prediction enclosures. Preserve nuisance uncertainty and reject unresolved searches.
- Allow JAX and jaxlib 0.8.2 or newer. The release checks and reference examples keep their existing pins. See [issue #16](https://github.com/gusmaogabriels/circx/issues/16).
- Use the public JAX x64 context in transport tests and check the inactive reaction residual at float64 roundoff. The test still requires exactly zero surface coverage. Solver tolerances are unchanged.

[Compare changes since 0.2.3](https://github.com/gusmaogabriels/circx/compare/v0.2.3...v0.3.0)

## 0.2.3

- Fix cross-species interference in standalone `upwind1`, `upwind2` and `muscl` transport. Each species now has its own inventory limit. The carrier reserve still applies to the mixture. Stabilize differentiation at trace inventories.
- Prevent negative reconstructed outflow and spurious advection through a closed inlet in standalone `upwind2`. Keep the mirrored outlet. See [transport and replay](docs/source/adaptive.md#conservative-transport-and-replay) for which results can change.
- Correct [right null-space dimensions](docs/source/subspaces.md) and apply the requested singular-value cutoff consistently to the projected gas matrix.
- Tighten [uncertainty checks](docs/source/measurements.md) for targets that depend on a parameter whose input column is exactly zero. Numerical rank and leakage thresholds still depend on scale.

[Compare changes since 0.2.2](https://github.com/gusmaogabriels/circx/compare/v0.2.2...v0.2.3)

## 0.2.2

- Add opt-in `oweno3` and `smooth_koren` reconstructions with conservative species and carrier limits. Keep the existing transport defaults.
- Expose four finite-rate TCAT plugins for the compact reconstructions, WENO5-Z and smooth MUSCL with a reconstructed outlet. See the [installed example](examples/tcat/README.md).
- Add [joint residual and Jacobian evaluation and gas–surface block elimination](docs/source/axial_options.md). Both are optional. Check performance on the intended problem.
- Include a [sharp-front benchmark](docs/source/examples/outlet_sensitivity.md) with an independent reference, a forcing-knot diagnostic and tests for forward and reverse derivatives.

[Compare changes since 0.2.1](https://github.com/gusmaogabriels/circx/compare/v0.2.1...v0.2.2)

## 0.2.1

- Add experimental `weno5z` and `muscl_outlet` options for [conservative transport](docs/source/adaptive.md#experimental-higher-order-axial-transport). Both retain the mirrored open outlet. The WENO stencil also supports periodic flow. Existing defaults are unchanged.
- Stabilize forward and reverse differentiation of the new flux limiters at trace inventories. Test the active limiter in single and double precision.
- Check the reconstructed outlet velocity in the adaptive step restriction. Keep carrier headroom for replay in single precision.

[Compare changes since 0.2.0](https://github.com/gusmaogabriels/circx/compare/v0.2.0...v0.2.1)

## 0.2.0

### Finite kinetics and fitting

- Couple axial transport to finite gas inventories and expose four TCAT solver entry points. The [axial example](examples/tcat/README.md) covers finite kinetics and equilibrium startup.
- Add opt-in guarded and adaptive rate evaluation in JAX x64. Standard arithmetic remains the default. The adaptive screen estimates cancellation in the rates. Check derivatives separately.
- Add a quadratic retry for eligible failed surface solves. The solver checks the full interval and original balances before it accepts a proposal.
- Add `refine_fit` to compare residuals, derivatives and projected gradients with a guarded evaluation and optionally restart a bounded fit.
- Add scaled kinetic solves, JAX optimization, precision checks for proposed reductions and spatial QE and PSSH screening. Refit each reduced model before comparing parameter estimates.
- Support instrument averages over fixed acquisition windows and readings on separate channel clocks.

### Transport and performance

- Add conservative limited transport with checks on gas inventories and carrier availability. Refine the time step and spatial grid independently to assess accuracy.
- Correct a reverse-mode derivative error in nested transport replay on CPU. A pulse regression checks the forward and reverse derivatives and a zero cotangent.
- Compile Lobatto collocation and the structured linear solver layout with JAX.
- Add fixed buffers for repeated CSP solves. The CSP convenience wrapper now times a single call. Use `benchmark=True` for its previous warm timing protocol.

### Reproducibility

- Pin the 17 campaign references and the E1 input to the public TCAT identifiability release v1.0.0.

[Compare changes since 0.1.0](https://github.com/gusmaogabriels/circx/compare/v0.1.0...v0.2.0)

## 0.1.0

Initial circx release.

- Integrate stiff ODEs and regular index-one DAEs through the Python API. Run constrained plug-flow and stirred-reactor models with steady surface balances.
- Support fixed chemical partitions, transport-corrected reaction extents, and differentiation through supported solvers.
- Validate registered models and save trajectories with the `circx` CLI.
- Check dimensions, conservation, trajectories and derivatives against independent controls. Include the E1, E8, RWGS and Harrick references with checksums and replay instructions.
- Provide the user manual, diagnostic instructions under `circx skill`, and installed-wheel validation workflows.
