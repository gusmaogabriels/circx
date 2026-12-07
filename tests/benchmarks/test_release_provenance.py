"""Release archives can be unpacked inside an unrelated checkout."""
from unittest.mock import patch

from benchmarks.release import provenance


def test_extracted_benchmark_never_queries_git(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    archive = tmp_path / "circx"
    archive.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(provenance, "SOURCE_ROOT", archive)

    with patch.object(provenance.subprocess, "check_output") as git:
        assert provenance.source_revision() is None
        git.assert_not_called()
