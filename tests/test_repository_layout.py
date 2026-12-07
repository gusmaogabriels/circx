"""Regression cases for the source layout check, including Git's index semantics."""
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


CHECK = Path(__file__).resolve().parents[1] / "scripts" / "check_layout.py"
layout = runpy.run_path(str(CHECK))


@pytest.fixture
def valid_paths():
    directories = layout["REQUIRED_DIRECTORIES"] - {"src"}
    fixtures = {directory + "/fixture.txt" for directory in directories}
    return layout["REQUIRED_FILES"] | fixtures | {"tests/test_model.py", layout["ARCHIVED_TEST"]}


def test_documented_layout_accepts_new_work(valid_paths):
    paths = valid_paths | {"SECURITY.md", ".editorconfig", "src/circx/new_solver.py", "examples/new_case.py"}
    assert layout["layout_errors"](paths, set()) == []


@pytest.mark.parametrize(("old", "new", "message"), [
    ("src/circx/__init__.py", "circx/__init__.py", "Missing required file: src/circx/__init__.py"),
    ("docs/source/conf.py", "paper/conf.py", "Unexpected top-level directory: paper"),
    ("tests/test_model.py", "scripts/test_model.py", "Place discoverable tests under tests/"),
    ("src/circx/core/fixture.txt", "src/legacy/kernel.py", "Installable code belongs under src/circx/"),
    ("examples/inputs/fixture.txt", "fit.py", "Unclassified repository-root file: fit.py"),
])
def test_misplaced_files_fail(valid_paths, old, new, message):
    errors = layout["layout_errors"]((valid_paths - {old}) | {new}, set())
    assert any(message in error for error in errors)


def test_staged_tree_and_force_added_artifacts(tmp_path, valid_paths):
    for name in valid_paths:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / ".gitignore").write_text("*.pyc\n")
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    subprocess.run(["git", "-C", tmp_path, "add", "."], check=True)

    def run_check():
        return subprocess.run([sys.executable, CHECK], cwd=tmp_path / "tests",
                              text=True, capture_output=True)

    assert run_check().returncode == 0
    note = tmp_path / "docs" / "source" / "index.md"
    local_notebook = "private-study" + "/thermal" + ".ipynb"
    workspace_path = "/" + "Users" + "/scientist/work/model.py"
    windows_path = "C:" + "\\" + "Users" + "\\scientist\\model.py"
    note.write_text("\n".join([local_notebook, workspace_path, windows_path]))
    subprocess.run(["git", "-C", tmp_path, "add", note], check=True)
    note.write_text("worktree edit\n")
    rejected = run_check()
    assert rejected.returncode == 1
    assert "index.md:1: notebook reference has no tracked target" in rejected.stderr
    assert rejected.stderr.count("replace the developer-local path") == 2
    notebook = tmp_path / "examples" / ("forward" + ".ipynb")
    notebook.write_text("{}")
    note.write_text(f"[Example](../../examples/{notebook.name})\n"
                    f"[{notebook.name}](https://example.org/models/{notebook.name})\n")
    subprocess.run(["git", "-C", tmp_path, "add", note, notebook], check=True)
    assert run_check().returncode == 0
    subprocess.run(["git", "-C", tmp_path, "rm", "--cached", "LICENSE"], check=True)
    (tmp_path / "tests" / "compiled.pyc").touch()
    subprocess.run(["git", "-C", tmp_path, "add", "-f", "tests/compiled.pyc"], check=True)
    result = run_check()
    assert result.returncode == 1
    assert "Missing required file: LICENSE" in result.stderr
    assert "Tracked file matches a repository .gitignore rule: tests/compiled.pyc" in result.stderr
