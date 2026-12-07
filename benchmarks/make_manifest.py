#!/usr/bin/env python3
"""make_manifest.py -- distill a DETERMINISTIC drift ledger from the benchmark
result JSONs.

The result JSONs carry noisy fields (wall_time jitters every run), so a raw
`git diff` on them is useless for spotting drift. This script extracts only the
CORRECTNESS-critical numbers (conversions, PSSH residual, conservation, success),
rounds them to a stable precision, and writes a sorted, deterministic
`benchmarks/results/MANIFEST.json`.

That MANIFEST is the drift ledger: committed to git, its diff history is the
record of exactly what moved over time. Regenerate after review with
`python benchmarks/make_manifest.py`. Compare the current results against the
committed baseline with `python benchmarks/check_drift.py`. Wall times are tracked
separately and never gate correctness.
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "benchmarks", "results")

MKM_CASES = ["ethylene_epoxidation_pfr", "co2_hydrogenation_pfr"]
STD_DAE = "standard_dae_results"
CERTIFY = ["pfr_certify_co2", "pfr_certify_ethylene"]

# Rounding: below-meaningful-drift precision so float noise does not churn the diff.
CONV_DECIMALS = 4          # conversions ~[0,1]; 1e-4 is well below any real drift
RESID_SIG = 3              # max_pssh spans 1e-9..1e10 -> significant figures


def _sig(x, n=RESID_SIG):
    """Round to n significant figures (stable across float noise)."""
    if x is None:
        return None
    x = float(x)
    if x == 0.0 or not (x == x):   # zero or NaN
        return x
    from math import floor, log10, isinf
    if isinf(x):
        return x
    d = n - 1 - floor(log10(abs(x)))
    return round(x, d)


def _conv(convs):
    if not isinstance(convs, dict):
        return None
    return {k: round(float(v), CONV_DECIMALS) for k, v in sorted(convs.items())}


# Candidate field names for the standard-DAE reference-solution error (group A is
# migrating the standard-DAE headline metric from constraint_violation to the
# error against a reference/oracle solution). Whichever is present is recorded
# under the stable key "ref_error"; if none is present it stays None (older
# results predating the migration).
_REF_ERROR_KEYS = (
    "ref_error", "reference_error", "ref_err", "error_vs_reference",
    "reference_solution_error", "ref_sol_error", "max_ref_error",
)


def _ref_error(v):
    """Extract whatever reference-solution accuracy field the entry carries."""
    for k in _REF_ERROR_KEYS:
        if k in v and v[k] is not None:
            return _sig(v[k])
    return None


def _status(v):
    """Classify a result entry into (ok: bool, status_class: str).

    Every method is recorded -- successes AND failures -- so a fail<->success
    flip is regression-tracked. The status class is a stable label for WHY a
    method is not ok, so 'standard coupled-DAE solvers fail at high kappa'
    (casadi_idas/pounce_dae solver failures, sksundae import failure) is
    captured in the ledger rather than silently dropped.
    """
    if bool(v.get("success", False)):
        return True, "success"
    err = str(v.get("error", "") or "").lower()
    if not err:
        return False, "solver_failure"
    if "skipped" in err or "not in paper" in err:
        return False, "skipped"
    if ("no module named" in err or "modulenotfound" in err
            or "not available" in err or "not installed" in err
            or "importerror" in err):
        return False, "import_failure"
    # Genuine numerical breakdown wins over a bare "timeout" substring.
    if ("unstable" in err or "did not converge" in err or "stiffness" in err
            or "diverge" in err or "singular" in err or "nan" in err
            or "status=-1" in err or "max_steps" in err):
        return False, "solver_failure"
    if "timeout" in err or "time limit" in err or "wall-clock" in err:
        return False, "timeout"
    return False, "solver_failure"


def _read_report(results_dir, name):
    with open(os.path.join(results_dir, name + ".json")) as report:
        return json.load(report)


def distill(results_dir=RESULTS):
    """Return the deterministic manifest dict distilled from the current JSONs.

    Schema 2: EVERY method is recorded (ok=true/false + a stable status class),
    so solver failures are tracked and a fail<->success flip is gated by
    check_drift. Wall time is still EXCLUDED; conversions/residuals rounded.
    """
    man = {"_schema": 2, "mkm": {}, "standard_dae": {}, "certify": {}}

    # --- MKM cases: per method -> conversions + PSSH residual + status ---
    for case in MKM_CASES:
        d = _read_report(results_dir, case)
        results = d.get("results", d)
        entry = {}
        for m, v in sorted(results.items()):
            if not isinstance(v, dict):
                continue
            ok, status = _status(v)
            entry[m] = {
                "conv": _conv(v.get("conversions")),
                "max_pssh": _sig(v.get("max_pssh")),
                "ok": ok,
                "status": status,
            }
        man["mkm"][case] = entry

    # --- standard DAE: per problem per solver -> cons/ref-error + steps + status ---
    d = _read_report(results_dir, STD_DAE)
    for prob, solvers in sorted(d.items()):
        if not isinstance(solvers, dict):
            continue
        pe = {}
        for s, v in sorted(solvers.items()):
            if not isinstance(v, dict):
                continue
            ok, status = _status(v)
            pe[s] = {
                "cons_viol": _sig(v.get("constraint_violation")),
                "ref_error": _ref_error(v),
                "n_steps": v.get("n_steps"),
                "ok": ok,
                "status": status,
            }
        man["standard_dae"][prob] = pe

    # --- CO2 certification: circx conv + independent RK4 reference + agreement ---
    for c in CERTIFY:
        d = _read_report(results_dir, c)
        man["certify"][d.get("case", c)] = {
            "ccspax_conv": _conv(d.get("ccspax_conversions")),
            "rk4_reference": _conv(d.get("rk4_reference")),
            "max_diff_vs_ccspax": _sig(d.get("max_abs_diff_vs_ccspax")),
            "rk4_converged": d.get("rk4_converged"),
        }

    return man


def _append_history(man):
    """Append one entry per manifest (re)generation to results/HISTORY.jsonl.

    This is the ITERATION LEDGER: an append-only record of how the benchmark
    evolved -- when a canonical run changed which metric, under which code
    version. Never rewritten, only appended; committed to git alongside
    MANIFEST.json. Skips the append when nothing changed vs the last entry
    (same content hash), so repeated regeneration is idempotent."""
    import hashlib
    import subprocess
    from datetime import datetime, timezone

    hist = os.path.join(RESULTS, "HISTORY.jsonl")
    content_hash = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()[:16]

    if os.path.exists(hist):
        with open(hist) as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        if lines and json.loads(lines[-1]).get("manifest_sha") == content_hash:
            return False  # no change vs last recorded state

    try:
        git_sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True,
            text=True, cwd=os.path.dirname(RESULTS)).stdout.strip() or None
    except Exception:
        git_sha = None

    # headline metrics for at-a-glance evolution tracking
    def _m(case, method, key):
        try:
            return man["mkm"][case][method][key]
        except (KeyError, TypeError):
            return None

    entry = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha,
        "manifest_sha": content_hash,
        "headline": {
            "ethylene_ccspax_pssh": _m("ethylene_epoxidation_pfr", "ccspax", "max_pssh"),
            "ethylene_ccspax_conv": _m("ethylene_epoxidation_pfr", "ccspax", "conv"),
            "co2_ccspax_pssh": _m("co2_hydrogenation_pfr", "ccspax", "max_pssh"),
            "co2_ccspax_conv": _m("co2_hydrogenation_pfr", "ccspax", "conv"),
        },
    }
    with open(hist, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return True


def main():
    man = distill()
    out = os.path.join(RESULTS, "MANIFEST.json")
    with open(out, "w") as f:
        json.dump(man, f, indent=2, sort_keys=True)
        f.write("\n")
    if _append_history(man):
        print(f"appended iteration entry to {os.path.join(RESULTS, 'HISTORY.jsonl')}")
    n_mkm = sum(len(v) for v in man["mkm"].values())
    n_dae = sum(len(v) for v in man["standard_dae"].values())
    n_fail = sum(1 for c in man["mkm"].values() for v in c.values() if not v["ok"])
    n_fail += sum(1 for p in man["standard_dae"].values() for v in p.values() if not v["ok"])
    print(f"wrote {out}")
    print(f"  MKM: {len(man['mkm'])} cases, {n_mkm} methods")
    print(f"  standard DAE: {len(man['standard_dae'])} problems, {n_dae} solver rows")
    print(f"  certify: {list(man['certify'].keys())}")
    print(f"  failing methods recorded (ok=false): {n_fail}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as err:
        raise SystemExit(f"Missing file: {err.filename}")
