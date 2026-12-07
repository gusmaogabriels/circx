#!/usr/bin/env bash
# Called by tag CI after qualification, with the original distribution artifact.
set -euo pipefail

die() { echo "$*" >&2; exit 1; }

repo=gusmaogabriels/circx
[[ ${GITHUB_REPOSITORY:?} == "$repo" ]] || die "Expected $repo"
check_repository() {
    gh api "repos/$repo" | jq -e --arg repo "$repo" \
        '.full_name == $repo and .visibility == "public"' >/dev/null
}
check_repository

version=$(python3 -c 'import runpy; print(runpy.run_path("src/circx/_version.py")["__version__"])')
tag="v$version"
[[ ${GITHUB_REF_NAME:?} == "$tag" ]] || die "Expected the package version tag $tag"
commit=$(git rev-parse HEAD)
[[ $(git cat-file -t "refs/tags/$tag") == tag ]] || die "Expected an annotated tag"
test "$(git rev-parse "refs/tags/$tag^{commit}")" = "$commit"
git merge-base --is-ancestor "$commit" "refs/remotes/origin/${DEFAULT_BRANCH:?}"

wheel="circx-$version-py3-none-any.whl"
source="circx-$version.tar.gz"
cd dist
shopt -s dotglob nullglob
files=(*)
[[ ${#files[@]} == 3 ]] || die "Expected exactly three distribution files"
for file in "$wheel" "$source" SHA256SUMS; do
    [[ -f $file && ! -L $file ]] || die "Missing or invalid distribution file $file"
done
# Validate the full manifest against locally computed hashes and canonical names.
diff <(sha256sum "$wheel" "$source" | sort) <(sort SHA256SUMS)
expected=$(sha256sum "$wheel" "$source" SHA256SUMS | \
    jq -Rn '[inputs | capture("^(?<hash>[0-9a-f]{64})  (?<name>.+)$") |
        {key: .name, value: ("sha256:" + .hash)}] | from_entries')

check_remote_tag() {
    test "$(gh api "repos/$repo/git/ref/tags/$tag" --jq .object.sha)" = "$(git rev-parse "refs/tags/$tag")"
}
check_remote_tag

# Listing also finds drafts. A failed lookup must stop before creating a release.
release=$(gh api --paginate "repos/$repo/releases?per_page=100" | jq -sc --arg tag "$tag" \
    '[.[][] | select(.tag_name == $tag)] |
     if length > 1 then error("multiple releases for tag") else .[0] end')
if [[ $release == null ]]; then
    release=$(gh api -X POST "repos/$repo/releases" -f tag_name="$tag" -F draft=true \
        -f name="circx $version" \
        -f body="See the [changelog](https://github.com/$repo/blob/$commit/CHANGELOG.md) for this release.")
fi
id=$(jq -er '.id | numbers' <<< "$release")
draft=$(jq -r '.draft | booleans' <<< "$release")
[[ $draft == true || $draft == false ]] || die "Invalid draft state"

# A partial draft can resume only if every existing asset matches qualification.
missing_assets() {
    gh api --paginate "repos/$repo/releases/$id/assets?per_page=100" |
        jq -sr --argjson expected "$expected" '
            add | if (map(.name) | unique | length) != length or
                     any(.[]; .state != "uploaded" or
                         ($expected[.name] == null) or .digest != $expected[.name])
                  then error("Unexpected, incomplete or conflicting release asset")
                  else (($expected | keys) - map(.name))[] end'
}
missing=$(missing_assets)
if [[ $draft == false ]]; then
    [[ -z $missing ]] || die "Published release is missing qualified assets"
    exit 0
fi
if [[ -n $missing ]]; then
    mapfile -t uploads <<< "$missing"
    gh release upload "$tag" "${uploads[@]}" --repo "$repo"
fi
missing=$(missing_assets)
[[ -z $missing ]] || die "Draft release is missing qualified assets"
check_repository
check_remote_tag
gh api -X PATCH "repos/$repo/releases/$id" -F draft=false --silent
