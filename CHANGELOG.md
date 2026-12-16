# Changelog

## Unreleased

- Add a JAX transport kernel with a conservative limiter and an opt-in axial example.
- Compile Lobatto collocation and the structured linear solver layout with JAX.
- Add fixed buffers for repeated CSP solves. The CSP convenience wrapper now times a single call. Use `benchmark=True` for its previous warm timing protocol.

## 0.1.0

Initial circx release.

- Integrate stiff ODEs and regular index-one DAEs through the Python API. Run constrained plug-flow and stirred-reactor models with steady surface balances.
- Support fixed chemical partitions, transport-corrected reaction extents, and differentiation through supported solvers.
- Validate registered models and save trajectories with the `circx` CLI.
- Check dimensions, conservation, trajectories and derivatives against independent controls. Include the E1, E8, RWGS and Harrick references with checksums and replay instructions.
- Provide the user manual, diagnostic instructions under `circx skill`, and installed-wheel validation workflows.
