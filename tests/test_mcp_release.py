"""The public release handoff never invokes cloud commands in CI."""

import importlib.util
import json
from pathlib import Path
import sys
import pytest

script = Path(__file__).resolve().parents[1] / "scripts" / "sync_mcp.py"
spec = importlib.util.spec_from_file_location("sync_mcp", script)
release = importlib.util.module_from_spec(spec)
path = sys.path.copy()
try:
    spec.loader.exec_module(release)
finally:
    sys.path[:] = path


@pytest.fixture
def remote(monkeypatch):
    commit = "a" * 40
    obj = "d" * 40
    names = ["circx-1.2.3-py3-none-any.whl", "circx-1.2.3.tar.gz", "SHA256SUMS"]
    data = {
        "": dict(
            full_name=release.PROJECT, id=1486362954, visibility="public", default_branch="main"
        ),
        "/releases/latest": dict(
            id=2,
            tag_name="v1.2.3",
            published_at="2026-01-01",
            draft=False,
            prerelease=False,
            assets=[dict(name=n, digest="sha256:" + "e" * 64, state="uploaded") for n in names],
        ),
        "/git/ref/tags/v1.2.3": dict(object=dict(type="tag", sha=obj)),
        "/git/tags/" + obj: dict(tag="v1.2.3", object=dict(type="commit", sha=commit)),
        f"/compare/{commit}...main?per_page=1": dict(merge_base_commit=dict(sha=commit)),
    }
    monkeypatch.setattr(release, "api", data.__getitem__)
    return data


@pytest.mark.parametrize(
    "key,value",
    [
        ("draft", True),
        ("prerelease", True),
        ("published_at", None),
        ("tag_name", "v1.2.3rc1"),
        ("tag_name", "v01.2.3"),
        ("assets", []),
    ],
)
def test_unpublished_or_malformed(remote, key, value):
    remote["/releases/latest"][key] = value
    with pytest.raises(ValueError):
        release.identity()


def test_public_ancestry_and_tag(remote):
    assert release.identity()["version"] == "1.2.3"
    with pytest.raises(ValueError):
        release.identity("v1.2.2")
    remote["/compare/" + "a" * 40 + "...main?per_page=1"]["merge_base_commit"]["sha"] = "0" * 40
    with pytest.raises(ValueError, match="outside"):
        release.identity()
    remote["/git/ref/tags/v1.2.3"]["object"]["type"] = "commit"
    with pytest.raises(ValueError, match="Annotated"):
        release.identity()
    remote[""]["visibility"] = "private"
    with pytest.raises(ValueError, match="public"):
        release.identity()


def test_no_silent_replacement(remote):
    pin = release.identity()
    assert release.check_progress(dict(tag="v1.2.2"), pin)
    assert not release.check_progress(pin, pin)
    for previous in [dict(pin, release_id=10), dict(pin, commit="f" * 40), dict(tag="v1.10.0")]:
        with pytest.raises(ValueError):
            release.check_progress(previous, pin)


def test_assets_and_pypi(remote, monkeypatch, tmp_path):
    pin = release.identity()
    monkeypatch.setattr(release.dist, "check_identity", lambda *args: None)
    hashes = {k: v for k, v in pin["hashes"].items() if k != "SHA256SUMS"}
    monkeypatch.setattr(release.dist, "release_files", lambda *args: ({}, hashes))
    monkeypatch.setattr(release.dist, "published_files", lambda *args: set())
    with pytest.raises(release.Waiting, match="PyPI"):
        release.prepare(pin, tmp_path)
    hashes[pin["wheel"]] = "f" * 64
    with pytest.raises(ValueError, match="Distribution changed"):
        release.prepare(pin, tmp_path)


@pytest.mark.parametrize("ok", [True, False])
def test_approval_receipt(remote, tmp_path, monkeypatch, ok):
    pin = release.identity()
    monkeypatch.setattr(release, "prepare", lambda *args: None)
    calls = []

    def fake(cmd, **kw):
        calls.append(cmd)
        receipt = {"pin": pin, "public_verified": ok}
        (Path(cmd[1]) / "verified.json").write_text(json.dumps(receipt))

    monkeypatch.setattr(release.subprocess, "run", fake)
    state = tmp_path / "sync"
    release.sync(state)
    assert not calls
    if ok:
        release.sync(state, worker=script)
        release.sync(state, worker=script)
        assert json.loads((state / "deployed.json").read_text()) == pin
    else:
        with pytest.raises(ValueError, match="confirm"):
            release.sync(state, worker=script)
        assert not (state / "deployed.json").exists()
        with pytest.raises(ValueError, match="incomplete"):
            release.sync(state, worker=script)
    assert len(calls) == 1
