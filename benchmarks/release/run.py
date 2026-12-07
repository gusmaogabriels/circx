"""Matched trajectory and constraint checks. Run with python -m benchmarks.release.run."""
import argparse
from importlib.metadata import version
import json
import platform
from pathlib import Path
import sys
from time import perf_counter

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from benchmarks.release.cases import coverage, heat_equation, langmuir, robertson, stiff_chain
from benchmarks.release.provenance import source_revision
from circx.mkm.reactors.qb_ode import build_integrator

jax.config.update("jax_enable_x64", True)
CASES = {"stiff_chain": stiff_chain, "heat_mol": heat_equation, "robertson": robertson,
         "langmuir_pssh": langmuir}
METHODS = ("circx", "Radau", "BDF", "Kvaerno5")
SETTINGS = {"coarse": (1e-5, 1e-9), "fine": (1e-8, 1e-12)}


def lift(case, states):
    if case.name != "langmuir_pssh":
        return states
    x = states[:, 0]
    theta = coverage(x)
    return np.column_stack((x, 1-x, 1-theta, theta))


def circx_pfr(case, level):
    import circx
    from circx.mkm.pssh import pssh

    columns = jnp.array([[-1., 1., 0., 0.], [0., 0., 1., -1.],
                         [-1., 1., 1., -1.], [1., -1., -1., 1.]])
    model = pssh(columns, ["A_g", "B_g", "*_s", "A*_s"], fnormalized=False)
    params = [jnp.log(jnp.array([4., 1., 2., 1.]))]
    y0 = jnp.asarray(np.r_[case.reference[0], 1.])
    # Expose the step cap explicitly. This solver has different controls from
    # an adaptive error-estimator tolerance. It also lands on requested points.
    step = .04 if level == "coarse" else .004

    def run():
        out = circx.solve(model, params, y0, t_final=1., P=1e5, T=300.,
                          rhoa=6.022e23, NA=6.022e23, tau_min=1e-8, tau_max=step, n_iter=6,
                          max_dxg=1e9, max_dxl=1e9, max_rel_dxg=1e9, budget=350,
                          warmstart=True, saveat=jnp.asarray(case.times))
        if not bool(out["success"]) or not np.asarray(out["save_mask"]).all():
            raise RuntimeError(f"CIRCX PFR status {int(out['status'])}")
        states = np.asarray(out["save_ys"])
        return np.asarray(out["save_Ws"]), states[:, :4], {"steps": int(out["n_steps"]), "max_step": step}
    return run


def runner(case, method, level):
    rtol, atol = SETTINGS[level]
    end = case.times[-1]
    y0 = jnp.asarray(case.initial)
    if method == "circx":
        if case.name == "langmuir_pssh":
            return circx_pfr(case, level)
        f = lambda y: case.rhs(jnp, y)
        solve = build_integrator(f, jax.jacfwd(f), len(y0), method="radau3",
                                 rtol=rtol, atol=atol, max_steps=4000,
                                 newton_iters=8, saveat=case.times)

        def run_circx():
            s = solve(y0, 0., end, case.first_step)
            if not bool(s["finished"]) or not np.asarray(s["sample_mask"]).all():
                raise RuntimeError("CIRCX did not reach every observation")
            return np.asarray(s["ts"]), np.asarray(s["ys"]), {"accepted": int(s["n_accepted"]),
                                                              "rejected": int(s["n_rejected"])}
        return run_circx
    if method == "IDA":
        from sksundae.ida import IDA

        def residual(t, y, yp, out):
            x, theta = y
            adsorption = 4*x*(1-theta) - theta
            product = 2*theta - (1-x)*(1-theta)
            out[:] = yp[0] + adsorption, adsorption - product

        def run_ida():
            x = case.initial[0]
            rate = -(9*x - 1)/(4 + 3*x)
            solver = IDA(residual, algebraic_idx=[1], rtol=rtol, atol=atol)
            s = solver.solve(case.times, np.array([x, coverage(x)]),
                             np.array([rate, 9*rate/(4 + 3*x)**2]))
            if not s.success:
                raise RuntimeError(s.message)
            a, theta = s.y.T
            return s.t, np.column_stack((a, 1-a, 1-theta, theta)), {"residual_evals": int(s.nfev)}
        return run_ida
    if method == "Kvaerno5":
        term = diffrax.ODETerm(lambda t, y, args: case.rhs(jnp, y))
        save = diffrax.SaveAt(ts=jnp.asarray(case.times))
        controller = diffrax.PIDController(rtol=rtol, atol=atol)

        def run_diffrax():
            s = diffrax.diffeqsolve(term, diffrax.Kvaerno5(), t0=0., t1=end,
                                    dt0=case.first_step, y0=y0, saveat=save,
                                    stepsize_controller=controller, max_steps=4000)
            return np.asarray(s.ts), lift(case, np.asarray(s.ys)), {
                "accepted": int(s.stats["num_accepted_steps"]), "rejected": int(s.stats["num_rejected_steps"])}
        return run_diffrax

    def run_scipy():
        s = solve_ivp(lambda t, y: case.rhs(np, y), (0., end), case.initial, method=method,
                      t_eval=case.times, first_step=case.first_step, rtol=rtol, atol=atol)
        if not s.success:
            raise RuntimeError(s.message)
        return s.t, lift(case, s.y.T), {"rhs_evals": s.nfev, "lu": s.nlu}
    return run_scipy


def score(case, times, states):
    if not np.array_equal(times, case.times) or states.shape != case.reference.shape:
        raise ValueError("Incomplete or misaligned trajectory")
    if not np.isfinite(states).all():
        raise ValueError("Nonfinite trajectory")
    budget = case.abs_budget + case.rel_budget * np.abs(case.reference)
    ratio = float(np.max(np.abs(states - case.reference) / budget))
    invariants = {}
    if case.name in ("stiff_chain", "robertson"):
        invariants["mass"] = float(np.max(np.abs(states.sum(axis=1) - 1)))
    if case.name == "langmuir_pssh":
        x, b, vacant, theta = states.T
        invariants["gas"] = float(np.max(np.abs(x + b - 1)))
        invariants["sites"] = float(np.max(np.abs(theta + vacant - 1)))
        invariants["surface_balance"] = float(np.max(np.abs((4*x + b)*vacant - 3*theta)))
    return {"worst_budget_fraction": ratio, "invariants": invariants, "minimum": float(states.min()),
            "meets_target": ratio <= 1 and states.min() >= -1e-8 and max(invariants.values(), default=0.) <= 1e-7}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true", help="also score a coarser setting")
    parser.add_argument("--case", choices=CASES, action="append", help="restrict a diagnostic run")
    args = parser.parse_args()
    rows = []
    levels = SETTINGS if args.sweep else ["fine"]
    report = {"revision": source_revision(),
              "environment": {"python": sys.version, "platform": platform.platform(), "backend": jax.default_backend(),
                              "jax_x64": jax.config.jax_enable_x64,
                              **{p: version(p) for p in ("circx", "numpy", "scipy", "jax", "jaxlib", "diffrax", "scikit-sundae")}},
              "cases": {}, "results": rows}
    for name in args.case or CASES:
        case = CASES[name]()
        report["cases"][name] = {"outputs": len(case.times), "abs_budget": case.abs_budget.tolist(),
                                 "rel_budget": case.rel_budget, "reference_check": case.reference_check}
        methods = (*METHODS, "IDA") if name == "langmuir_pssh" else METHODS
        for method in methods:
            for level in levels:
                row = {"case": name, "solver": method, "setting": level}
                if name != "langmuir_pssh" or method != "circx":
                    row["rtol"], row["atol"] = SETTINGS[level]
                rows.append(row)
                try:
                    start = perf_counter()
                    solve = runner(case, method, level)
                    times, states, work = solve()
                    row["first_seconds"] = perf_counter() - start
                    row.update(score(case, times, states))
                    start = perf_counter()
                    times, states, work = solve()
                    row["repeat_seconds"] = perf_counter() - start
                    repeated = score(case, times, states)
                    row["meets_target"] = row["meets_target"] and repeated["meets_target"]
                    row["work"] = work
                except Exception as exc:
                    row.update(error=f"{type(exc).__name__}: {exc}", meets_target=False)
                print(name, method, level, row.get("worst_budget_fraction", row.get("error")), flush=True)
    report["passed"] = all("error" not in r and (r["setting"] != "fine" or r["meets_target"]) for r in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
