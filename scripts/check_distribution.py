"""Check the contents of the source distribution and wheel before qualification."""
import argparse
from configparser import ConfigParser
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
from zipfile import ZipFile

# These ledgers describe the reviewed reference inventories. Pinning the ledgers
# also detects a missing file when its entry disappears from the same archive.
PAPER = "examples/validation/paper-reference-sha256.txt"
HARRICK = "benchmarks/harrick_isotope_switch/"
RWGS = "examples/validation/rwgs_750k/rwgs_750k_mp80.json"
MANIFESTS = {
    "examples/validation/SHA256SUMS": (
        "examples/validation/", "61fa1e98bcdf4848afee3a07c755c97b0961ed8f6a8b9e7ed93630e9ff6e1515"),
    PAPER: ("", "dbeea18bc4b053ed447b88cc04403969f73667f2a68eca0adb74dab2fbc0a7d1"),
    "benchmarks/harrick_isotope_switch/SHA256SUMS": (
        "benchmarks/harrick_isotope_switch/", "efce16f3bf95f58a3e01bc56efbd701da3980150d89b1baa4efc72051baf26de"),
}
CAMPAIGN_REVISION = "25e2873b8ce29132d9e0b2eaefe11c0e86d5c85a"
E1 = "examples/validation/e1_500k/results/e1-v3-candidate.json"
DENSE_E1 = "frozen/tcat_500K_truth.json"
DENSE_E1_SHA256 = "36a069d419d1295020ca8175af1a8d204cfe48a2133c218735f9246053f30f48"
SURFACE = "circx/data/shomate/gusmao_cu111_surface.json"
SURFACE_SHA256 = "3b8d338d37f1c479cea222f64a78b74912c5e3e5c7a45140f0b00c27bcce6f08"
LOCAL_REFERENCE_FILES = {"grabow_cu111.json", "nist_shomate.py", "webbook_co2.json",
                         "extra_gases.json", "cs200055d_si_001.pdf"}


def campaign_path(name):
    """Map packaged paths to the names used in the campaign's frozen tree."""
    if name.startswith("benchmarks/harrick_isotope_switch/results/"):
        return "frozen/circx/harrick/" + name.split("/results/", 1)[1]
    if name.startswith("examples/validation/e8_500k/"):
        return "frozen/circx-e8/" + PurePosixPath(name).name
    return "frozen/circx/" + PurePosixPath(name).name


def check_campaign(checkout, paper_hashes):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args])

    paths = git("ls-tree", "-r", "--name-only", CAMPAIGN_REVISION, "--",
                "frozen/circx", "frozen/circx-e8").decode().splitlines()
    expected = {path for path in paths if PurePosixPath(path).name not in {"SHA256SUMS", "README.md"}}
    if expected != paper_hashes.keys():
        raise ValueError(f"Campaign inventory differs: {sorted(expected ^ paper_hashes.keys())}")
    for path, digest in {**paper_hashes, DENSE_E1: DENSE_E1_SHA256}.items():
        if sha256(git("show", f"{CAMPAIGN_REVISION}:{path}")).hexdigest() != digest:
            raise ValueError(f"Campaign reference checksum mismatch: {path}")
    print(f"Verified {len(expected)} campaign files and the external E1 input at {CAMPAIGN_REVISION}")


def check_files(names, required, excluded):
    missing = required.difference(names)
    unexpected = sorted(name for name in names if set(PurePosixPath(name).parts) & excluded)
    if missing or unexpected:
        raise ValueError(f"Missing files: {sorted(missing)}. Unexpected files: {unexpected}")


def main(directory, campaign=None):
    (wheel,) = directory.glob("*.whl")
    (source,) = directory.glob("*.tar.gz")
    required = {"circx/__init__.py", "circx/__main__.py", "circx/cli.py", SURFACE,
                "circx/skills/circx-diagnostics/SKILL.md"}
    excluded = {".git", "__pycache__", "_archive", "_experimental", "migration",
                "hosted-mcp", "mcp_server.py", "http_api.py"} | LOCAL_REFERENCE_FILES
    with ZipFile(wheel) as archive:
        check_files(set(archive.namelist()), required, excluded)
        (entry_points,) = [name for name in archive.namelist() if name.endswith(".dist-info/entry_points.txt")]
        config = ConfigParser()
        config.read_string(archive.read(entry_points).decode())
        if dict(config["console_scripts"]) != {"circx": "circx.cli:main"}:
            raise ValueError("The release must provide the circx command line")
        if sha256(archive.read(SURFACE)).hexdigest() != SURFACE_SHA256:
            raise ValueError("Wheel Cu(111) surface fits differ from the reviewed dataset")
    with tarfile.open(source, "r:gz") as archive:
        members = {str(PurePosixPath(*PurePosixPath(member.name).parts[1:])): member
                   for member in archive.getmembers() if member.isfile()}
        if sha256(archive.extractfile(members["src/" + SURFACE]).read()).hexdigest() != SURFACE_SHA256:
            raise ValueError("Source distribution Cu(111) surface fits differ from the reviewed dataset")
        paper_hashes = {}
        for manifest, (base, digest) in MANIFESTS.items():
            checksums = archive.extractfile(members[manifest]).read()
            if sha256(checksums).hexdigest() != digest:
                raise ValueError(f"Reviewed reference inventory changed: {manifest}")
            listed = set()
            for line in checksums.decode().splitlines():
                expected, name = line.split(maxsplit=1)
                listed.add(name)
                data = archive.extractfile(members[base + name]).read()
                if sha256(data).hexdigest() != expected:
                    raise ValueError(f"Packaged reference checksum mismatch: {base}{name}")
                if manifest == PAPER:
                    paper_hashes[campaign_path(name)] = expected
            if base == HARRICK:
                permitted = listed | {"README.md", "SHA256SUMS", "results/.gitattributes"}
                extras = {name.removeprefix(base) for name in members if name.startswith(base)} - permitted
                if extras:
                    raise ValueError(f"Files outside the forward benchmark inventory: {sorted(extras)}")
        provenance = json.load(archive.extractfile(members[RWGS]))["provenance"]
        for key in ("reference", "precision_comparison", "rk4_comparison"):
            record = provenance[key]
            name = str(PurePosixPath(RWGS).parent / record["artifact"])
            data = archive.extractfile(members[name]).read()
            if sha256(data).hexdigest() != record["sha256"]:
                raise ValueError(f"RWGS provenance checksum mismatch: {name}")
        e1 = json.load(archive.extractfile(members[E1]))
        if e1["tcat_reference_sha256"] != DENSE_E1_SHA256:
            raise ValueError("The packaged E1 fixture cites a different TCAT reference")
        files = set(members)
    source_files = {f"src/{name}" for name in required}
    check_files(files, source_files | {"LICENSE", "README.md", "CITATION.cff", "pyproject.toml",
                "tests/test_cstr_pressure.py", "requirements/validation.txt",
                "examples/thermochemistry/assemble_cu111.py", "tests/benchmarks/reference_thermochemistry.py"},
                excluded | {"AGENTS.md"})
    if campaign is not None:
        check_campaign(campaign, paper_hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--campaign", type=Path, help="TCAT campaign Git checkout for independent verification")
    args = parser.parse_args()
    main(args.directory, args.campaign)
