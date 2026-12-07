"""Identify the source checkout that contains the benchmark drivers."""
from pathlib import Path
import subprocess


SOURCE_ROOT = Path(__file__).resolve().parents[2]


def source_revision() -> str | None:
    git_dir = SOURCE_ROOT / ".git"
    if not git_dir.exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "--git-dir", str(git_dir), "rev-parse", "--verify", "HEAD"],
            cwd=SOURCE_ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
