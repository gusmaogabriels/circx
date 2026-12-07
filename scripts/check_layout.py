"""Validate the staged Git tree against the layout documented in the README."""
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
import sys


ROOT_DIRECTORIES = {".github", "benchmarks", "docs", "examples", "requirements", "scripts", "src", "tests"}
ROOT_METADATA_PATTERNS = ("*.md", "*.toml", "*.cfg", "*.ini", ".*.yaml", ".*.yml", ".editorconfig", ".gitattributes")
REQUIRED_DIRECTORIES = ROOT_DIRECTORIES | {
    "benchmarks/release", "benchmarks/verification", "docs/source", "examples/inputs",
    "examples/validation", "src/circx/core", "src/circx/data", "src/circx/mkm",
    "src/circx/skills", "src/circx/thermo",
}
REQUIRED_FILES = {
    ".github/main-ruleset.json", ".github/workflows/ci.yml", ".github/workflows/release.yml", ".gitignore",
    ".readthedocs.yaml", "AGENTS.md", "CHANGELOG.md", "CITATION.cff", "CONTRIBUTING.md",
    "DATA-SOURCES.md", "LICENSE", "README.md", "llms.txt", "pyproject.toml",
    "docs/requirements.txt", "docs/source/conf.py", "docs/source/index.md",
    "examples/validation/paper-reference-sha256.txt", "requirements/validation.txt",
    "scripts/check_layout.py", "tests/test_repository_layout.py",
    "src/circx/__init__.py", "src/circx/_version.py", "src/circx/cli.py",
    "src/circx/__main__.py",
}
# This archived campaign input is distributed and verified by checksum.
ARCHIVED_TEST = "examples/validation/harrick_500k/historical/test_harrick.py"

# This expression is shared by Git's extended regex and Python's regex engine.
LOCAL_REFERENCE = (
    r"file:[/]{3}|/(Users|home|Volumes|scratch|private/(tmp|var/folders)|var/folders)/"
    r"|[a-z]:[\\/]+Users[\\/]+|~/(Desktop|Documents|Downloads)/|docs/analysis/goal_[0-9]{4}"
)
NOTEBOOK = re.compile(r"[\w./@+-]+[.]ipynb\b", re.IGNORECASE)
WEB_LINK = re.compile(r"\[[^\]]*\]\(https?://[^)\s]+\)|https?://[^\s<>)]+\b")


def source_reference_errors(root, files):
    """Check staged text for machine paths and references to absent notebooks."""
    result = subprocess.run(
        ["git", "-C", root, "grep", "--cached", "--no-color", "-Iniz", "-E",
         LOCAL_REFERENCE + r"|[.]ipynb", "--"],
        capture_output=True,
    )
    if result.returncode == 1:
        return []
    result.check_returncode()
    errors = []
    local = re.compile(LOCAL_REFERENCE, re.IGNORECASE)
    for record in result.stdout.splitlines():
        name, number, content = record.decode("utf-8", errors="replace").split("\0", 2)
        line = WEB_LINK.sub("", content)
        if local.search(line):
            errors.append(f"{name}:{number}: replace the developer-local path")
        for reference in NOTEBOOK.findall(line):
            relative = posixpath.join(posixpath.dirname(name), reference)
            if not {posixpath.normpath(reference), posixpath.normpath(relative)} & files:
                errors.append(f"{name}:{number}: notebook reference has no tracked target")
    return errors


def layout_errors(files, ignored):
    errors = [f"Missing required file: {name}" for name in REQUIRED_FILES - files]
    directories = set()
    for name in files:
        path = PurePosixPath(name)
        directories.update(parent.as_posix() for parent in path.parents)
        top = path.parts[0]
        if len(path.parts) == 1:
            if name not in REQUIRED_FILES and not any(path.match(p) for p in ROOT_METADATA_PATTERNS):
                errors.append(f"Unclassified repository-root file: {name}")
        elif top not in ROOT_DIRECTORIES:
            errors.append(f"Unexpected top-level directory: {top}")
        elif top == "src" and path.parts[1] != "circx":
            errors.append(f"Installable code belongs under src/circx/: {name}")
        if (path.match("test_*.py") or path.match("*_test.py")) and top != "tests" and name != ARCHIVED_TEST:
            errors.append(f"Place discoverable tests under tests/: {name}")
    errors.extend(f"Missing required directory: {name}/" for name in REQUIRED_DIRECTORIES - directories)
    errors.extend(f"Tracked file matches a repository .gitignore rule: {name}" for name in ignored)
    return sorted(set(errors))


def main():
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())

    def tracked(*options):
        data = subprocess.check_output(["git", "-C", root, "ls-files", "--cached", "-z", *options])
        return {os.fsdecode(name) for name in data.split(b"\0") if name}

    files = tracked()
    errors = layout_errors(files, tracked("--ignored", "--exclude-per-directory=.gitignore"))
    errors.extend(source_reference_errors(root, files))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Repository layout passed for {len(files)} tracked files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
