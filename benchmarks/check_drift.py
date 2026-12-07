#!/usr/bin/env python3
"""check_drift.py -- compare the CURRENT benchmark results against the committed
MANIFEST.json baseline and report exactly what drifted.

This is the drift gate. It distills the current result JSONs the same way
make_manifest.py does, diffs them against the committed ledger, and prints a
table of every correctness number that moved. It exits non-zero if any
CORRECTNESS metric drifted beyond tolerance, so it can gate CI / the pipeline.

Tolerances (correctness only -- wall time is never checked here):
  * conversions   : |Δ| > 2e-3            -> DRIFT (species conversion moved)
  * max_pssh      : ratio outside [1/10,10] -> DRIFT (residual moved >1 decade)
  * cons_viol     : > 1e-9 when baseline ~0 -> DRIFT (conservation broke)
  * ref_error     : ratio outside [1/10,10] -> DRIFT (reference-solution error moved)
  * ok flip       : success<->failure       -> DRIFT (load-bearing status flip)
  * status reclass: failure->failure change -> reported (not a hard failure)
  * ok / converged: any change             -> DRIFT (status flip)
  * missing reports or removed metrics     -> hard failure
  * added methods or metrics               -> informational

Usage: python benchmarks/check_drift.py (compare, exit 1 on drift)
Accept reviewed drift with python benchmarks/make_manifest.py, then commit.
"""
import json
import math
import os
import sys

from make_manifest import distill, RESULTS

CONV_TOL = 2e-3
PSSH_RATIO = 10.0
CONS_ABS = 1e-9


def _flat(man):
    """Flatten the manifest into {dotted.path: value} for correctness fields only."""
    out = {}
    for case, methods in man.get("mkm", {}).items():
        for m, v in methods.items():
            for sp, x in (v.get("conv") or {}).items():
                out[f"mkm.{case}.{m}.conv.{sp}"] = ("conv", x)
            out[f"mkm.{case}.{m}.max_pssh"] = ("pssh", v.get("max_pssh"))
            out[f"mkm.{case}.{m}.ok"] = ("flag", v.get("ok"))
    # DAE step counts measure work and can change at fixed accuracy.
    for prob, solvers in man.get("standard_dae", {}).items():
        for s, v in solvers.items():
            out[f"dae.{prob}.{s}.cons_viol"] = ("cons", v.get("cons_viol"))
            out[f"dae.{prob}.{s}.ref_error"] = ("pssh", v.get("ref_error"))
            out[f"dae.{prob}.{s}.ok"] = ("flag", v.get("ok"))
    for case, v in man.get("certify", {}).items():
        for field in ("ccspax_conv", "rk4_reference"):
            for sp, x in (v.get(field) or {}).items():
                out[f"certify.{case}.{field}.{sp}"] = ("conv", x)
        out[f"certify.{case}.rk4_converged"] = ("flag", v.get("rk4_converged"))
        out[f"certify.{case}.max_diff_vs_ccspax"] = ("pssh", v.get("max_diff_vs_ccspax"))
    return out


def _method_status(man):
    """Return {dotted.method.path: (ok, status)} for every recorded method.

    Covers MKM methods and standard-DAE solvers so a fail<->success flip on any
    of them can be gated. The 'standard coupled-DAE solvers fail at high kappa'
    claim (casadi_idas/pounce_dae solver_failure, sksundae import_failure) lives
    here: if any of those flip to success -- or a passing method flips to
    failure -- the pipeline must fail.
    """
    out = {}
    for case, methods in man.get("mkm", {}).items():
        for m, v in methods.items():
            out[f"mkm.{case}.{m}"] = (v.get("ok"), v.get("status"))
    for prob, solvers in man.get("standard_dae", {}).items():
        for s, v in solvers.items():
            out[f"dae.{prob}.{s}"] = (v.get("ok"), v.get("status"))
    return out


def _drift(kind, base, cur):
    """Return (is_drift, note) for a single metric."""
    if base is None or cur is None:
        return (base != cur, "missing" if base != cur else "")
    if kind == "flag":
        return (base != cur, f"{base} -> {cur}" if base != cur else "")
    b, c = float(base), float(cur)
    if not (math.isfinite(b) and math.isfinite(c)):
        return True, f"non-finite measurement: {b} -> {c}"
    if kind == "conv":
        d = abs(c - b)
        return (d > CONV_TOL, f"Δ={c-b:+.4f}")
    if kind == "cons":
        return (c > CONS_ABS and b <= CONS_ABS, f"{b:.2e} -> {c:.2e}")
    if kind == "pssh":
        if b == 0 or c == 0:
            return (b != c, f"{b:.2e} -> {c:.2e}")
        ratio = c / b
        return (ratio > PSSH_RATIO or ratio < 1.0 / PSSH_RATIO, f"{b:.2e} -> {c:.2e} ({ratio:.1f}x)")
    return (False, "")


def main(results_dir=RESULTS):
    base_path = os.path.join(results_dir, "MANIFEST.json")
    if not os.path.exists(base_path):
        print("no MANIFEST.json baseline -- run `python benchmarks/make_manifest.py` first to create it.")
        return 2
    with open(base_path) as baseline:
        base_man = json.load(baseline)
    try:
        cur_man = distill(results_dir)
    except FileNotFoundError as err:
        print(f"Missing required benchmark report: {err.filename}")
        return 2
    base = _flat(base_man)
    cur = _flat(cur_man)

    # --- explicit fail<->success gate (load-bearing status flips) ---
    base_st = _method_status(base_man)
    cur_st = _method_status(cur_man)
    ok_flips, status_reclass = [], []
    for m in sorted(set(base_st) & set(cur_st)):
        b_ok, b_status = base_st[m]
        c_ok, c_status = cur_st[m]
        if b_ok is not None and c_ok is not None and b_ok != c_ok:
            b_lab = b_status or ("success" if b_ok else "failure")
            c_lab = c_status or ("success" if c_ok else "failure")
            ok_flips.append((m, f"{b_lab} -> {c_lab}"))
        elif b_status != c_status:
            status_reclass.append((m, f"{b_status} -> {c_status}"))

    keys = sorted(set(base) | set(cur))
    drifts, changes, added, removed = [], [], [], []
    for k in keys:
        if k not in cur:
            removed.append(k)
            continue
        kind, cv = cur[k]
        if k not in base:
            added.append(k)
        # An added metric has no historical delta, but must still be finite.
        _, bv = base.get(k, cur[k])
        is_drift, note = _drift(kind, bv, cv)
        if is_drift:
            drifts.append((k, note))
        elif note and note.strip("Δ=+0.").strip() and note not in ("", "0.0000"):
            # changed but within tolerance -> informational
            if kind in ("conv",) and note not in ("Δ=+0.0000", "Δ=-0.0000"):
                changes.append((k, note))

    print("=" * 78)
    print("  BENCHMARK DRIFT REPORT  (current results vs committed MANIFEST.json)")
    print("=" * 78)
    if added:
        print(f"\n  + {len(added)} new metric(s):")
        for k in added[:20]:
            print(f"      + {k}")
    if removed:
        print(f"\n  - {len(removed)} removed metric(s):")
        for k in removed[:20]:
            print(f"      - {k}")
    if status_reclass:
        print(f"\n  ~ {len(status_reclass)} failure reclassification(s) (informational):")
        for k, note in status_reclass[:30]:
            print(f"      ~ {k}  {note}")
    if changes:
        print(f"\n  ~ {len(changes)} within-tolerance change(s) (informational):")
        for k, note in changes[:30]:
            print(f"      ~ {k}  {note}")
    if ok_flips:
        print(f"\n  !! {len(ok_flips)} FAIL<->SUCCESS STATUS FLIP(S):")
        for k, note in ok_flips:
            print(f"      !! {k}  {note}")
    if drifts:
        print(f"\n  !! {len(drifts)} CORRECTNESS DRIFT(S) beyond tolerance:")
        for k, note in drifts:
            print(f"      !! {k}  {note}")
    if removed or ok_flips or drifts:
        print("\n  Review the drift. If accepted, run `python benchmarks/make_manifest.py` to")
        print("  rewrite the baseline and commit it (the git diff IS the drift record).")
        print("=" * 78)
        return 1
    print("\n  No correctness drift beyond tolerance. Baseline holds.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
