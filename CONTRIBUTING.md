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

The `circx main checks` job passes only when the layout, distribution,
installed-wheel tests, numerical comparisons, docs and Lean jobs all succeed.
To enforce it in GitHub, import
[`.github/main-ruleset.json`](.github/main-ruleset.json) under **Settings → Rules →
Rulesets** in each repository. The rule requires the check from GitHub Actions
on the current base and protects `main` against deletion and force pushes.
For an exact-SHA promotion, qualify that SHA on a review branch in the
destination repository before fast-forwarding `main`.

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
