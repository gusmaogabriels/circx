---
name: circx-diagnostics
description: Diagnose CIRCX trajectories, compare an installed solver against an independent control, and prepare reproducible GitHub bug reports or feature requests when a user enables reporting.
---

# Diagnose a CIRCX run

Use `circx --version` and `circx capabilities` to identify the installed methods.
For a registered model, use `circx validate INPUT.json` to check its schema.
For a Python model, retain the smallest callbacks, parameters, units, initial
state, output grid and solver settings that reproduce the observation.

Read the saved `summary.json` for the backend, precision, input hash and first
failed sample. For a Python run, inspect the success flag and saved states.
Compare the components at common output coordinates, including a trace species
or a transient peak when it matters to the experiment. For a unit check, declare the state and rate bases, calculate the dimensionless groups with `circx.units.pi_basis` from the `units` extra, and check numerical conversions separately. Record the reference temperature and pressure of any standard flow. For constrained systems
evaluate the algebraic residual using the gas and surface state at that same
coordinate. Compare with an analytic solution, an independent solver, or a
refinement run and give the acceptance tolerance in the units being tested.
If a report concerns speed, record hardware, thread count, problem size, achieved
accuracy, first-call time and warmed execution time separately.

## Report or follow up

Use the repository and sharing permissions selected by the user. With reporting
enabled, search the issue tracker for the model, method or error with
`gh issue list --repo OWNER/REPO --state all --search 'SEARCH TERMS'`.
Check an existing issue's linked fix and the release that contains it. Re-run
the reproducer with that version before marking it resolved.

`circx feedback` prints a local report template. Include the installed version,
a small shareable reproducer, expected and observed values, the reference and
measured error. Supply a short example and success criterion for a feature request.
Use reviewed synthetic inputs when the original data are restricted. For an
authorized submission, post the reviewed report to the matching issue, or use
`gh issue create --repo OWNER/REPO --title 'TITLE' --body-file REPORT.md`.
Return the issue URL and the tested version. Keep the report local when sharing
has not been authorized.
