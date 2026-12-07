"""CI reimplementations of two pinned public test problems. See the accompanying README."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np

from benchmarks.release.cases import Problem, robertson
from benchmarks.release.provenance import source_revision
from benchmarks.release.run import runner, score

POUNCE_SOURCE = ("https://github.com/jkitchin/pounce/blob/"
                 "dc2430e46a15d2168df7602230094ac4b52d9c30/python/tests/test_dae.py")
DISCOPT_SOURCE = ("https://github.com/jkitchin/discopt/blob/"
                  "8c13df859b84d8d0ddef45e7d989a02ce76002fb/python/tests/test_dae_fd_mol.py")


def conserved_robertson():
    from pounce.ode import solve_dae

    case = robertson(end=1e4)

    def residual(t, y, derivative):
        kinetics = case.rhs(np, y)
        return np.r_[derivative[:2] - kinetics[:2], y.sum() - 1.]

    def pounce(rtol, atol):
        solution = solve_dae(residual, (0., case.times[-1]), case.initial,
                             yp0=[-.04, .04, 0.], consistent="assume",
                             t_eval=case.times, rtol=rtol, atol=atol)
        if not solution.success:
            raise RuntimeError(solution.message)
        return score(case, solution.t, solution.y.T)

    # Preserve the original solver tolerances and report their trajectory error.
    original = pounce(1e-7, 1e-9)
    direct_dae = pounce(1e-8, 1e-12)
    times, states, _ = runner(case, "circx", "fine")()
    circx = score(case, times, states)
    return {"source": POUNCE_SOURCE, "times": len(times), "end": 1e4,
            "reference_refinement_fraction": case.reference_check,
            "pounce_upstream_tolerances": original, "pounce_direct_dae": direct_dae, "circx_ode": circx,
            "passed": original["invariants"]["mass"] < 1e-12 and original["meets_target"] and
                      direct_dae["meets_target"] and circx["meets_target"]}


def heat():
    import discopt.modeling as dm
    from discopt.dae import BoundaryCondition, ContinuousSet, MOLBuilder, SpatialSet

    ns = 5
    grid = np.arange(1, ns + 1) / (ns + 1)
    shape = np.sin(np.pi * grid)
    decay = .4 * (ns + 1)**2 * np.sin(np.pi / (2 * (ns + 1)))**2
    checks = []
    for steps in (5, 10, 20):
        times = np.linspace(0., .5, steps + 1)
        model = dm.Model("release_heat")
        mesh = MOLBuilder(model, ContinuousSet("t", bounds=(0, .5), nfe=steps),
                          SpatialSet("z", bounds=(0, 1), npts=ns),
                          time_method="finite_difference", fd_method="backward")
        boundary = BoundaryCondition("dirichlet", 0.)
        mesh.add_field("u", initial=lambda z: np.sin(np.pi*z), bounds=(-2., 2.),
                       bc_left=boundary, bc_right=boundary)
        mesh.set_pde(lambda t, z, field, gradient, curvature, controls: {"u": .1 * curvature["u"]})
        mesh.discretize()
        model.minimize(0 * mesh.get_field("u")[0, 0])
        fit = model.solve()
        if fit.status != "optimal":
            raise RuntimeError(f"DiscOpt status {fit.status}")
        reported_t, reported_x, field = mesh.extract_solution(fit, "u")
        np.testing.assert_allclose(reported_t, times, rtol=0, atol=1e-14)
        np.testing.assert_allclose(reported_x, grid, rtol=0, atol=1e-14)
        field = np.asarray(field)
        if field.shape != (steps + 1, ns) or not np.isfinite(field).all():
            raise ValueError("Invalid DiscOpt heat field")
        exact = np.exp(-times[:, None] * decay) * shape
        be = (1 + decay*.5/steps)**(-np.arange(steps + 1)[:, None]) * shape

        def rhs(xp, y):
            extended = xp.pad(y, (1, 1))
            return .1 * (ns + 1)**2 * (extended[2:] - 2*extended[1:-1] + extended[:-2])

        case = Problem("upstream_heat", times, shape, rhs, exact,
                       np.full(ns, 1e-7), 2e-5, .001)
        ts, circx, _ = runner(case, "circx", "fine")()
        checks.append({"time_steps": steps, "discopt_status": fit.status,
                       "backward_euler_error": float(np.max(np.abs(field - be))),
                       "time_discretization_error": float(np.max(np.abs(field - exact))),
                       "circx": score(case, ts, circx)})
    errors = np.array([check["time_discretization_error"] for check in checks])
    orders = np.log2(errors[:-1] / errors[1:])
    ok = all(c["backward_euler_error"] <= 2e-6 and c["circx"]["meets_target"] for c in checks)
    return {"source": DISCOPT_SOURCE, "diffusivity": .1, "interior_nodes": ns,
            "meshes": checks, "temporal_orders": orders.tolist(),
            "passed": bool(ok and np.all((orders > .85) & (orders < 1.15)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = {}
    for name, run in [("pounce_robertson", conserved_robertson), ("discopt_heat", heat)]:
        try:
            cases[name] = run()
        except Exception as exc:
            cases[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    report = {"revision": source_revision(),
              "versions": {p: version(p) for p in ["circx", "discopt", "pounce-solver", "jax", "scipy"]},
              "cases": cases, "passed": all(row["passed"] for row in cases.values())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    sys.exit(main())
