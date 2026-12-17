"""Forward-only adaptive transport example. Run python -m examples.tcat.adaptive."""

import numpy as np
from .bed_example.tcat_declared import compile_axial_integrator, first_failure
from .run import experiment, switch_operators


def main():
    mech, run = experiment()
    grid, ops = switch_operators((mech, run), "upwind2")
    total = ops["concentration_total"]
    inlet = np.zeros((200, 3))
    inlet[:, 1] = 0.18
    inlet[100:, 0] = 0.045
    args = (np.ones(9), inlet * total, np.zeros((grid.n_nodes, 4)), np.zeros((grid.n_nodes - 1, 3)))
    for scheme in ("upwind2", "muscl"):
        previous = None
        for n in (8, 16, 32):
            solve, _ = compile_axial_integrator(
                mech,
                run.bed,
                grid,
                ops,
                velocity="psu-variable",
                rate_basis="per-site",
                limited=True,
                adaptive_scheme=scheme,
                max_fraction=1.0 / n,
            )
            y, theta, res, checks = solve.with_diagnostics(*args)
            if not bool(checks["trajectory_valid"]) or not float(res) <= 1.0e-10:
                raise ArithmeticError((scheme, n, first_failure(checks)))
            gas = np.array(y[:, -1]) / total
            sites = np.array(theta[:, 1:])
            if previous is not None:
                print(
                    scheme,
                    n,
                    "minimum substeps per half, change in outlet ppm",
                    np.max(abs(gas - previous[0])) * 1.0e6,
                    "and site fraction",
                    np.max(abs(sites - previous[1])),
                )
            previous = gas, sites


if __name__ == "__main__":
    main()
