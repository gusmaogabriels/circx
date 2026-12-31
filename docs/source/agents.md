# Python users and coding agents

People and agents share the same numerical methods, input checks and result
contracts. Start with capability discovery before selecting a model.

## Connect to the circx MCP

Choose **Streamable HTTP** in your MCP client, set authentication to **None**,
and enter `https://circx-mcp-31437449809.us-east1.run.app/mcp`.
Call `cli_guide` for the solver revision and local commands. Call `example_input`
with `{"name": "oscillator"}` and pass the returned `spec` to `validate_input`.
The local CLI example below runs the same oscillator. [Connection guide](https://gusmaogabriels.github.io/circx/mcp/)

### Check the solver version

Hosted validation, local simulations and catalog discovery have separate
release schedules. Installing CircX leaves hosted services unchanged.
Compare the solver version and revision from the hosted `cli_guide` with
`circx capabilities` on your machine. If versions differ, use the matching
local CLI to validate and run the model. A server's own version can differ
from the solver it calls.

- **Hosted CircX** provides examples, validation and command guidance.
  Use public or synthetic inputs only.
- **Local CircX adapter** supports simulation and trajectory readback over
  standard input and output. If you have the separate `circx-mcp` adapter,
  run `circx-mcp --cli /path/to/circx --runs-dir ./runs --print-config`
  with the intended executable. Check its `capabilities` before solving.
- **Catalog discovery** links to released CircX packages. Check the package
  pin returned by the catalog before following its installation guide.

## Command interface

Install the release on the machine where you want the results. Download the example input from the matching tag into a fresh working directory.

```sh
python -m pip install circx==0.3.1
curl -fsSLO https://raw.githubusercontent.com/gusmaogabriels/circx/v0.3.1/examples/inputs/oscillator.json
```

Installing circx provides the `circx` command. You can also invoke it with `python -m circx`.

```sh
circx --version
circx capabilities
circx schema
circx validate oscillator.json
circx simulate oscillator.json --output results/oscillator
circx feedback
circx skill
```

Discovery and validation do not import JAX. The simulation runs on the machine
where you invoke `circx simulate`.

Simulation creates a new directory containing normalized `input.json`,
`summary.json` and `trajectory.npz`. Existing directories are never overwritten.
The summary records version, backend, precision, input hash, complete state
shape and wall time including import, compilation and solve. Arrays include
all states, times and acceptance diagnostics.

Exit codes are 0 for success, 2 for invalid input or an artifact-path error and
3 for a reported numerical failure. Inspect structured output and the saved
history, not only the process exit code.

## Verify paper references

Clone the tagged source with `git clone --branch v0.3.1 https://github.com/gusmaogabriels/circx.git`. From the checkout root, verify the 17 campaign file hashes and run the two
Harrick regression tests.

```sh
python -m pip install '.[test]'
shasum -a 256 -c examples/validation/paper-reference-sha256.txt
python -m pytest -q tests/identifiability/test_harrick.py
```

The [pinned paper replay guide](https://github.com/gusmaogabriels/circx/blob/ed4f5ff523659e1998694e985131c7379d3dadf6/examples/validation/README.md#identifiability-paper-replay)
also covers the separate dense E1 input held by TCAT.

## Feedback

Run `circx skill` to read the diagnostic and reporting instructions bundled in the installed wheel. The skill covers checking known issues, reproducing numerical failures, and following up on fixes in a tagged release. Users choose the repository and permission to submit a report.

`circx feedback` produces an empty versioned report for a minimal reproducer,
expected/observed behavior and environment. It does not inspect private files,
collect credentials or submit an issue. The user can review the report and
share it through their preferred issue tracker.
