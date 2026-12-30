"""Poll the public stable release from a trusted operator host. No cloud access here."""

import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_pypi_release as dist

PROJECT = "gusmaogabriels/circx"
DOCS = "https://gusmaogabriels.github.io/circx/docs"
EXAMPLES = ("oscillator", "batch", "cstr")
NUMBER = "(?:0|[1-9][0-9]*)"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def version(tag):
    require(re.fullmatch(rf"v{NUMBER}\.{NUMBER}\.{NUMBER}", tag), "Stable release required")
    return tuple(map(int, tag[1:].split(".")))


def api(path, raw=False):
    cmd = ["gh", "api", "--hostname", "github.com", f"repos/{PROJECT}{path}"]
    if raw:
        cmd.extend(["-H", "Accept: application/vnd.github.raw+json"])
    blob = subprocess.check_output(cmd, timeout=60)
    return blob if raw else json.loads(blob)


def identity(tag=None):
    repo = api("")
    require(
        repo["full_name"] == PROJECT
        and repo["id"] == 1486362954
        and repo["visibility"] == "public"
        and repo["default_branch"] == "main",
        "Not the public CircX repository",
    )
    r = api("/releases/latest")
    require(
        r["published_at"] and r["draft"] is False and r["prerelease"] is False,
        "Release not published or not stable",
    )
    require(tag is None or r["tag_name"] == tag, "Expected the latest published tag")
    tag = r["tag_name"]
    version(tag)
    v = tag[1:]
    ref = api(f"/git/ref/tags/{tag}")["object"]
    require(ref["type"] == "tag", "Annotated tag required")
    obj = api("/git/tags/" + ref["sha"])
    commit = obj["object"]["sha"]
    require(
        obj["tag"] == tag
        and obj["object"]["type"] == "commit"
        and re.fullmatch("[0-9a-f]{40}", commit),
        "Tag identity mismatch",
    )
    compare = api(f"/compare/{commit}...main?per_page=1")
    require(compare["merge_base_commit"]["sha"] == commit, "Tag is outside public main")
    assets = {a["name"]: a["digest"] for a in r["assets"] if a["state"] == "uploaded"}
    wheel = f"circx-{v}-py3-none-any.whl"
    source = f"circx-{v}.tar.gz"
    require(
        len(r["assets"]) == 3
        and set(assets) == {wheel, source, "SHA256SUMS"}
        and all(re.fullmatch("sha256:[0-9a-f]{64}", d or "") for d in assets.values()),
        "Expected three released files with digests",
    )
    return dict(
        tag=tag,
        version=v,
        commit=commit,
        tag_object=ref["sha"],
        release_id=r["id"],
        wheel=wheel,
        source=source,
        hashes={k: h[7:] for k, h in assets.items()},
        guide=f"{DOCS}/{v}/agents.html#command-interface",
    )


def check_progress(previous, current):
    if not previous:
        return True
    if previous == current:
        return False
    require(
        version(current["tag"]) > version(previous["tag"]),
        "Rollback or modified release requires manual review",
    )
    return True


class Waiting(Exception):
    """Publication has not finished. No deployment has been attempted."""


def prepare(pin, out):
    tag, wheel, source = pin["tag"], pin["wheel"], pin["source"]
    files, hashes = dist.release_files(tag, wheel, source)
    dist.check_identity(files, pin["version"], wheel, source)
    require(
        hashes == {name: pin["hashes"][name] for name in (wheel, source)},
        "Distribution changed during preparation",
    )
    if dist.published_files(pin["version"], hashes) != set(hashes):
        raise Waiting("Awaiting both matching PyPI distributions")
    try:
        with urlopen(pin["guide"].split("#")[0], timeout=25) as response:
            html = response.read()
    except HTTPError as exc:
        if exc.code != 404:
            raise
        raise Waiting("Awaiting versioned documentation") from exc
    require(
        b'id="command-interface"' in html and f"Version {pin['version']}<".encode() in html,
        "Versioned CLI guide is not ready",
    )
    commit = pin["commit"]

    def source_bytes(path):
        return api(f"/contents/{path}?ref={commit}", raw=True)

    require(
        f'__version__ = "{pin["version"]}"'.encode() in source_bytes("src/circx/_version.py"),
        "Release source version mismatch",
    )
    examples = out / "examples"
    examples.mkdir()
    digests = {}
    for name in EXAMPLES:
        data = source_bytes(f"examples/inputs/{name}.json")
        require(isinstance(json.loads(data), dict), "Expected a model object")
        (examples / f"{name}.json").write_bytes(data)
        digests[name] = sha256(data).hexdigest()
    (out / wheel).write_bytes(files[wheel])
    (out / "release.json").write_text(
        json.dumps(dict(pin, examples=digests), sort_keys=True) + "\n"
    )
    require(identity(tag) == pin, "Release changed while staging")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True) + "\n")
    tmp.replace(path)


def sync(state, tag=None, worker=None):
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (state / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pin = identity(tag)
        done = state / "deployed.json"
        previous = json.loads(done.read_text()) if done.exists() else None
        pending = state / "in-progress.json"
        if worker:
            require(not pending.exists(), "Review incomplete deployment before retry")
        if worker and not check_progress(previous, pin):
            print("Already verified", pin["tag"])
            return
        with tempfile.TemporaryDirectory(dir=state) as td:
            out = Path(td).resolve()
            prepare(pin, out)
            if worker:
                require(
                    worker.is_absolute() and worker.is_file(), "Expected a trusted local worker"
                )
                save(pending, pin)
                subprocess.run(
                    [str(worker), str(out)],
                    check=True,
                    env=dict(
                        os.environ, CIRCX_RELEASE_SCRIPTS=str(Path(__file__).resolve().parent)
                    ),
                )
                receipt = json.loads((out / "verified.json").read_text())
                require(
                    receipt["pin"] == pin and receipt["public_verified"] is True,
                    "Worker did not confirm the public endpoint",
                )
                save(state / "receipt.json", receipt)
                save(done, pin)
                pending.unlink()
                print("Deployed and verified", pin["tag"])
            else:
                dest = state / f"{pin['tag']}-{pin['commit']}"
                require(not dest.exists(), "Use an empty directory for a fresh preview")
                out.rename(dest)
                print("Prepared only", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", help="Require this exact current tag")
    p.add_argument("--state", type=Path, required=True)
    p.add_argument(
        "--worker", type=Path, help="Enable deployment by this operator-approved program"
    )
    p.add_argument(
        "--interval", type=int, help="Poll for new releases every N seconds on an approved host"
    )
    args = p.parse_args()
    if args.interval is not None and (args.interval < 300 or args.tag or not args.worker):
        p.error("--interval requires at least 300 seconds, a worker and no fixed tag")
    os.umask(0o077)
    os.environ["GH_HOST"] = "github.com"
    try:
        while True:
            try:
                sync(args.state, args.tag, args.worker)
            except Waiting as pending:
                if not args.interval:
                    raise
                print(str(pending), file=sys.stderr, flush=True)
            if not args.interval:
                break
            sys.stdout.flush()
            time.sleep(args.interval)
    except Exception as exc:
        print(f"CircX MCP synchronization failed: {exc}", file=sys.stderr)
        sys.exit(1)
