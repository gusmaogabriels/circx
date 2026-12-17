"""Change kinetic clock rates at fixed reversible ratios and equilibrium K3."""

import numpy as np
from examples.tcat.run import experiment, switch_operators
from examples.tcat.bed_example.tcat_declared import compile_axial_integrator, first_failure


def run():
    mech, run = experiment()
    grid, ops = switch_operators((mech, run), "upwind2")
    initial = np.zeros((grid.n_nodes - 1, 3))
    theta = np.zeros((grid.n_nodes, 4))
    total = ops["concentration_total"]
    rates = 10.0 ** np.array([1.1, -4.7, 1.1, -4.7, 5.8, 5.7, -18.1, 5.7, 11.5])
    for scheme in ("upwind2", "muscl"):
        pending = [1, 200, 500, 1000, 10000]
        for r in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            if not pending:
                break
            ops_r = dict(ops, dt=0.004 / r)
            # The limited example recomputes both transport groups from dt.
            # Dense transport matrices in ops are unused on this path.
            solve, _ = compile_axial_integrator(
                mech,
                run.bed,
                grid,
                ops_r,
                velocity="psu-variable",
                rate_basis="per-site",
                limited=True,
                adaptive_scheme=scheme,
                max_fraction=min(1.0, r / 8),
            )
            t = np.arange(199 * r + 1) / r
            inlet = total * np.column_stack(
                (0.045 * np.clip(t - 99, 0, 1), np.full(len(t), 0.18), np.zeros(len(t)))
            )
            for factor in pending.copy():
                k = rates.copy()
                k[[0, 1, 2, 3, 5, 6, 7, 8]] *= factor
                assert k[4] == rates[4]
                f, b = [0, 2, 5, 7], [1, 3, 6, 8]
                np.testing.assert_allclose(k[f] / k[b], rates[f] / rates[b], rtol=1e-14, atol=0)
                gas, cover, res, diag = solve.with_diagnostics(k, inlet, theta, initial)
                failure = first_failure(diag)
                if failure is None:
                    assert bool(diag["trajectory_valid"]) and float(res) <= 1.0e-10
                    assert np.all(diag["endpoint_domain"]) and np.isfinite(gas).all()
                    assert (
                        np.min(gas) >= 0 and np.min(cover) >= 0 and np.max(cover.sum(axis=-1)) <= 1
                    )
                    pending.remove(factor)
                else:
                    assert not bool(diag["trajectory_valid"]) and not np.isfinite(res)
                print(scheme, factor, 4 / r, "ms", failure or "feasible", float(res), flush=True)
        assert 1 not in pending
        print(scheme, "unresolved after last attempt", pending, flush=True)


if __name__ == "__main__":
    run()
