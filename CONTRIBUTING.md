# Contributing

Use `main` as the default branch in both repositories. Prepare reviewed changes
on the development repository's `main`. Promote a qualified commit to the
public repository's `main` by fast-forward and tag that same commit for the
release. Keep working branches and historical branches in the development
repository.

Install `.[test,dev,docs]` in an isolated environment. Run the interface suite,
the declared numerical gate selection and a strict documentation build before
proposing changes. CI builds an installed wheel to catch missing files and source
tree import dependencies.

## Repository layout and main checks

Follow the [repository layout](README.md#repository-layout). Keep the installable
package in `src/circx/`, discoverable tests in `tests/`, example inputs and paper
references in `examples/`, numerical benchmarks in `benchmarks/` and the manual in
`docs/source/`. Stage file moves, then run the same layout check used by CI.

```sh
python scripts/check_layout.py
python -m pytest tests/test_repository_layout.py
```

The check reads the Git index, detects misplaced files and missing entry points,
and flags tracked files that match the repository's ignore rules. It also rejects
developer-specific filesystem paths and references to missing notebooks. Cite a
published source or point to a file readers can open from the checkout. Intentional
changes to a top-level directory or a required path belong in the same PR as
the updated layout check and documentation.

## Qualifying a change locally

The public repository requires the `circx/local-validation` commit status
on the current pull request head. The branch must be up to date with
`main`. The [ruleset](.github/main-ruleset.json) also prevents deletion
and force pushes. Repository writers and integrations with status access
can submit the result. The rule does not pin a particular GitHub App.

Use [the validation workflow](.github/workflows/ci.yml) as the job list.
Run the layout check, distribution build and validation, installed-wheel
test matrix, pulsed CO benchmark, external comparisons, strict documentation
build and Lean proofs. Use the same wheel across environments and retain
the commit ID, checksum and per-job results. The Actions job named
`circx main checks` reports a separate status.

The local status does not disable GitHub Actions. For local-only validation,
include `[skip ci]` in the branch commit and squash commit messages before
pushing or merging. Keep the PR head commit marked when updating the PR.
Version tags can trigger the release workflow. Create one only when ready
to publish.

Before submitting results, confirm that both the head and base still
match the tested revisions. Report success only after all seven groups
pass. Read the status back on the exact head. A new commit requires fresh
validation. A squash merge creates a different commit, so compare the
merged tree with the tested tree before preparing a release.

## Release a version

1. Set the package version in `src/circx/_version.py` and `CITATION.cff`, and
   record the changes in `CHANGELOG.md`. Review the data listed in
   [DATA-SOURCES.md](DATA-SOURCES.md) for the intended distribution.
2. Qualify the release commit on the development repository. Promote its exact
   SHA to `main` in the distinct public circx repository. Check GitHub's reported
   repository identity and the public branch SHA before tagging.
3. For the first release, connect the public repository to Read the Docs and
   Zenodo. Check its first hosted documentation build. On the public repository,
   push an annotated tag such as `v0.1.0` at the qualified commit.
4. Tag CI builds the wheel from the source distribution and runs the installation,
   numerical, documentation and Lean checks. On success it publishes the same
   wheel, source distribution and `SHA256SUMS` as assets of the GitHub Release.
   Check the published assets and the Zenodo version DOI. Activate and verify
   the tagged documentation on Read the Docs.
5. For the first PyPI release, register a pending trusted publisher for project
   `circx`, owner `gusmaogabriels`, repository `circx`, workflow
   `publish-pypi.yml` and environment `pypi`. Restrict that GitHub environment
   to `main`. Run the **publish a GitHub release to PyPI** workflow from `main`
   with the published tag. It verifies the GitHub wheel and source archive and
   uploads each file still missing on PyPI. A retry checks existing SHA-256
   hashes before continuing. [PyPI trusted publisher setup](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
