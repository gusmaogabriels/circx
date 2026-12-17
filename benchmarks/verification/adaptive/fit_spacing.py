"""Measure grid and output-spacing effects on a synthetic nonlinear fit."""

from functools import lru_cache
import numpy as np
from scipy.optimize import minimize_scalar
from bed_refinement import study
import circx as cx


def observe(x):
    # Exact detector response for a linear interpolant at 1 ms. Integrating
    # tau dy/dt + y = x gives the detector mean on each trailing exposure.
    step, tau = 0.001, 0.015
    decay = np.exp(-step / tau)
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(y)):
        y[i] = (
            decay * y[i - 1]
            + (1 - decay) * x[i - 1]
            + (1 - tau * (1 - decay) / step) * (x[i] - x[i - 1])
        )
    area = np.vstack([np.zeros(2), np.cumsum(0.5 * step * (x[1:] + x[:-1]), axis=0)])
    end = np.arange(10, 791, 10)[:, None] + [0, 2]
    start = end - 10
    i = np.arange(2)
    return (area[end, i] - area[start, i] - tau * (y[end, i] - y[start, i])) / 0.010


def check():
    np.testing.assert_allclose(observe(np.ones((797, 2))), 1, atol=1e-12, rtol=0)
    t = np.arange(797) * 0.001
    reference = None

    def evaluate(n, names, rates, run):
        nonlocal reference
        assert tuple(names[:2]) == ("k1", "k_1")

        @lru_cache(None)
        def trajectory(v):
            trial = rates.copy()
            trial[:2] *= np.exp(v)
            return run(trial)[0][:, -1, [0, 2]].copy()

        if n == 161:
            reference = observe(trajectory(0.0))
            return
        span = np.ptp(reference, axis=0)
        sd = 0.0003 * span
        # Keep the reference, solver, detector and calibration model fixed.
        # Reconstruct only the *fit* trajectory from the retained nodes.
        shifts = []
        for stride in (1, 2, 4):
            W = cx.exposure_weights(t[::stride], t, 0)

            def predict(v):
                return observe(np.einsum("ij,jk->ik", W, trajectory(v)[::stride]))

            def objective(v):
                p = predict(v)
                loss = 0.0
                for j in range(2):
                    design = np.column_stack((p[:, j], np.full(len(p), span[j])))
                    coef, _, rank, _ = np.linalg.lstsq(design, reference[:, j], rcond=None)
                    assert rank == 2 and coef[0] > 0
                    loss += np.sum(((design @ coef - reference[:, j]) / sd[j]) ** 2)
                return loss / 2

            p = predict(0.0)
            jac = [(predict(0.01) - predict(-0.01)).T.ravel() / 0.02]
            for unit in np.eye(2):
                jac.extend([(p * unit).T.ravel(), (np.ones_like(p) * span * unit).T.ravel()])
            estimate = cx.measurement_change(
                reference.T.ravel(),
                p.T.ravel(),
                sigma=np.repeat(sd, len(p)),
                jacobian=np.column_stack(jac),
                target_gradient=np.eye(5)[0],
            )
            fit = minimize_scalar(
                objective, bounds=(-0.5, 0.5), method="bounded", options={"xatol": 1e-5}
            )
            assert estimate.estimable and fit.success and abs(fit.x) < 0.49
            assert fit.fun < objective(0.0)
            assert min(objective(fit.x - 0.01), objective(fit.x + 0.01)) > fit.fun
            assert abs(estimate.target_shift - fit.x) < 0.02
            print(
                stride,
                "ms, RMS",
                estimate.distance / np.sqrt(p.size),
                "local log shift",
                estimate.target_shift,
                "refitted log shift",
                fit.x,
                "percent change",
                100 * np.expm1(fit.x),
                flush=True,
            )
            shifts.append(fit.x)
        assert shifts[0] > shifts[1] > 0 > shifts[2]

    study(None, ["upwind2"], ["moderate-empty"], [(161, 4, 64), (81, 4, 64)], on_solution=evaluate)


if __name__ == "__main__":
    check()
