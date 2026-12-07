"""Partition pytest's own discovery and preserve every module's JUnit status."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

import pytest


class Inventory:
    def __init__(self):
        self.skipped = []

    def pytest_collectreport(self, report):
        if report.skipped:
            self.skipped.append({"node": report.nodeid, "reason": str(report.longrepr)})

    def pytest_collection_finish(self, session):
        self.per_module = defaultdict(list)
        for item in session.items:
            self.per_module[str(item.path.relative_to(session.config.rootpath))].append(item.nodeid)
        self.modules = sorted(self.per_module)
        self.count = len(session.items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("shard must be between zero and shards minus one")
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = Inventory()
    code = pytest.main(["--collect-only", "-qq", "tests"], plugins=[inventory])
    if code != 0:
        return int(code)
    modules = inventory.modules[args.shard::args.shards]
    if not modules:
        parser.error("shard contains no tests")
    records = []
    report = {"collected_across_shards": inventory.count, "modules": modules, "skipped_at_collection": inventory.skipped, "results": records}
    failed = bool(inventory.skipped)
    for module in modules:
        nodes = inventory.per_module[module]
        name = module.replace("/", "_")
        xml = args.output / f"{name}.xml"
        print(f"Running {module} ({len(nodes)} tests)", flush=True)
        run = subprocess.run([sys.executable, "-m", "pytest", module, "-q", "-ra",
                              "--tb=short", f"--junitxml={xml}"], check=False)
        rec = {"file": module, "expected_tests": len(nodes), "exit_code": run.returncode}
        if xml.exists():
            suite = ElementTree.parse(xml).find("testsuite")
            rec.update({k: int(suite.get(k)) for k in ("tests", "errors", "failures", "skipped")})
        failed |= (run.returncode != 0 or rec.get("tests") != len(nodes)
                   or any(rec.get(key, 0) for key in ("skipped", "errors", "failures")))
        records.append(rec)
        (args.output / "inventory.json").write_text(json.dumps(report, indent=2) + "\n")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
