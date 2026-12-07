"""Stage the published circx distributions that are still missing on PyPI."""

from email.parser import BytesHeaderParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile


REPO = "repos/gusmaogabriels/circx"


def release_files(tag, wheel, source):
    release = json.loads(subprocess.check_output(["gh", "api", f"{REPO}/releases/tags/{tag}"]))
    if (
        release["tag_name"] != tag
        or release["draft"] is not False
        or release["prerelease"] is not False
        or not release["published_at"]
    ):
        raise ValueError("Expected a published stable GitHub release")
    assets = release["assets"]
    if sorted(asset["name"] for asset in assets) != sorted([wheel, source, "SHA256SUMS"]):
        raise ValueError("Expected only the wheel, source distribution and SHA256SUMS")

    files = {}
    for asset in assets:
        name = asset["name"]
        data = subprocess.check_output(
            [
                "gh",
                "api",
                "-H",
                "Accept: application/octet-stream",
                f"{REPO}/releases/assets/{asset['id']}",
            ]
        )
        if asset["state"] != "uploaded" or asset["digest"] != f"sha256:{sha256(data).hexdigest()}":
            raise ValueError(f"GitHub asset digest or state mismatch for {name}")
        files[name] = data
    manifest = files.pop("SHA256SUMS").decode("ascii").splitlines()
    hashes = {name: sha256(data).hexdigest() for name, data in files.items()}
    if sorted(manifest) != sorted(f"{digest}  {name}" for name, digest in hashes.items()):
        raise ValueError("SHA256SUMS differs from the downloaded distributions")
    return files, hashes


def check_identity(files, version, wheel, source):
    with ZipFile(BytesIO(files[wheel])) as package:
        wheel_info = package.read(f"circx-{version}.dist-info/METADATA")
    with tarfile.open(fileobj=BytesIO(files[source]), mode="r:gz") as package:
        source_info = package.extractfile(f"circx-{version}/PKG-INFO").read()
    for info in (wheel_info, source_info):
        metadata = BytesHeaderParser().parsebytes(info)
        if metadata.get_all("Name") != ["circx"] or metadata.get_all("Version") != [version]:
            raise ValueError("Distribution metadata differs from the release name or version")


def published_files(version, hashes):
    try:
        with urlopen(f"https://pypi.org/pypi/circx/{version}/json", timeout=20) as response:
            listing = json.load(response)
    except HTTPError as error:
        error.close()
        if error.code == 404:
            return set()
        raise
    if listing["info"]["name"] != "circx" or listing["info"]["version"] != version:
        raise ValueError("PyPI returned a different project or version")
    existing = set()
    for file in listing["urls"]:
        name = file["filename"]
        if (
            name in existing
            or name not in hashes
            or file["yanked"] is not False
            or file["digests"]["sha256"] != hashes[name]
        ):
            raise ValueError(f"Unexpected, yanked or conflicting PyPI distribution: {name}")
        existing.add(name)
    return existing


def main(tag):
    number = r"(?:0|[1-9][0-9]*)"
    if not re.fullmatch(rf"v{number}\.{number}\.{number}", tag):
        raise ValueError("Expected a stable release tag such as v0.1.0")
    version = tag[1:]
    wheel = f"circx-{version}-py3-none-any.whl"
    source = f"circx-{version}.tar.gz"
    files, hashes = release_files(tag, wheel, source)
    check_identity(files, version, wheel, source)
    missing = hashes.keys() - published_files(version, hashes)
    if missing:
        directory = Path("pypi-dist")
        directory.mkdir()
        for name in sorted(missing):
            (directory / name).write_bytes(files[name])
    for name in sorted(hashes):
        status = "ready to publish" if name in missing else "already on PyPI"
        print(f"{hashes[name]}  {name} ({status})", file=sys.stderr)
    print("pending=" + ("true" if missing else "false"))
    print("hashes=" + json.dumps(hashes, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
