# Python users and coding agents

People and agents share the same numerical methods, input checks and result
contracts. Start with capability discovery before selecting a model.

## Connect through GitHub MCP

Set the server URL in your MCP client to
`https://api.githubcopilot.com/mcp/x/repos/readonly` and sign in to GitHub
with an account that can read the repository.
[GitHub MCP connection guide](https://github.com/github/github-mcp-server/blob/main/docs/remote-server.md)

Use `search_repositories` with the query `repo:gusmaogabriels/circx`.
Use `get_file_contents` to read `docs/source/agents.md` and
`examples/inputs/oscillator.json` in that repository. For a versioned run,
read the files at the same tag or commit you check out locally.

## Command interface

From a shell on the machine where you want the results, clone and install circx.

```sh
git clone https://github.com/gusmaogabriels/circx.git
cd circx
python -m pip install .
```

Installing circx provides the `circx` command. You can also invoke it with `python -m circx`.

```sh
circx --version
circx capabilities
circx schema
circx validate examples/inputs/oscillator.json
circx simulate examples/inputs/oscillator.json --output results/oscillator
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

## Feedback

Run `circx skill` to read the diagnostic and reporting instructions bundled in the installed wheel. The skill covers checking known issues, reproducing numerical failures, and following up on fixes in a tagged release. Users choose the repository and permission to submit a report.

`circx feedback` produces an empty versioned report for a minimal reproducer,
expected/observed behavior and environment. It does not inspect private files,
collect credentials or submit an issue. The user can review the report and
share it through their preferred issue tracker.
