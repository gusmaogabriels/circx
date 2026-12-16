"""Independent continuous Fourier reference and nonlinear refits for the pilot."""

import jax
import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

import circx as cx
from examples import experiment_resolution as demo


def exact(nx, nt, p=0.0):
    # A uniform part and one Fourier mode solve the linear PDE exactly.
    # Augment with state integrals to evaluate each physical exposure.
    x = np.arange(nx) / nx
    times = np.linspace(0.0, 1.0, nt + 1)
    h = np.zeros((nt + 1, nx, 4))
    data = np.zeros((2, 10))
    for mode, amplitude in [(0, 0.2), (1, 0.08)]:
        q = 2 * np.pi * mode
        matrix = demo.generator(p).astype(complex)
        matrix[0, 0] -= 1j * q * demo.SPEED + q * q * demo.DISPERSION
        start = amplitude * np.array([1, 0.5, 0.005, 0])
        phase = np.exp(1j * q * x)
        for i, t in enumerate(times):
            h[i] += (phase[:, None] * (expm(t * matrix) @ start)).real
        augmented = np.zeros((8, 8), complex)
        augmented[:4, :4] = matrix
        augmented[4:, :4] = np.eye(4)
        for j, width in enumerate([0.02, 0.05]):
            average = expm(augmented * width)[4 + j, :4] / width
            for i, t in enumerate(demo.STARTS):
                data[j, i] += (average @ expm(matrix * t) @ start).real
    return h, data.ravel()


def refit(nx, nt, model, data, true_extent):
    # Profile each constant offset exactly for equal independent noise.
    def residual(p):
        delta = (demo.run(nx, nt, model, float(p[0])).record - data).reshape(2, -1)
        return (delta - delta.mean(axis=1, keepdims=True)).ravel()

    fit = least_squares(residual, [0.0], diff_step=1e-4, gtol=1e-12)
    assert fit.success
    return demo.run(nx, nt, model, float(fit.x[0])).extent - true_extent


def check():
    for sd, tol, guard, expected in [
        (0.005, 0.002, None, "QE + QSS"),
        (0.005, 0.0005, None, "full"),
        (0.005, 0.0005, 1e-4, "full"),
        (0.0005, 0.0005, None, "full"),
    ]:
        r = demo.resolve(sd, tol, guard)
        assert r.success and r.model == expected
        nx, nt = r.grid
        history, data = exact(nx, nt)
        truth = history[-1, :, 3].mean()
        full = demo.simulate(nx, nt)
        trial = full.trial
        err = abs(history - trial.history).max(axis=(0, 1))
        print("grid", nx, nt, "max species errors", err, "exact mol P", truth)
        print("exchange, accumulation", trial.exchange, trial.accumulation)
        assert err.max() < 2e-4
        assert abs(trial.extent - truth) < 1e-10
        assert demo.screened("QE + QSS", 0.01)(nx, nt, full) is None
        assert np.linalg.matrix_rank(full.jacobian) == 3
        # Independently differentiate exact exposures and extent.
        left, minus = exact(4, 1, -0.0001)
        right, plus = exact(4, 1, 0.0001)
        assert abs((right[-1, :, 3] - left[-1, :, 3]).mean() / 0.0002 - full.gradient[0]) < 1e-8
        grad_gap = np.max(abs((plus - minus) / 0.0002 - full.jacobian[:, 0]))
        print("max sensitivity error", grad_gap)
        if sd == 0.005 and tol == 0.0005 and guard is None:
            # Negative control. A stable extent need not give converged sensitivities.
            assert grad_gap > 5e-5
        else:
            assert grad_gap < 5e-5
        for model in dict.fromkeys([r.model, *demo.CANDIDATES]):
            f = demo.simulate(nx, nt, model)
            change = cx.measurement_change(
                data,
                f.trial.record,
                sigma=sd,
                jacobian=f.jacobian,
                target_gradient=f.gradient,
                target_change=f.trial.extent - truth,
            )
            actual = refit(nx, nt, model, data, truth)
            print(
                model, "D", change.distance, "shift mol", change.target_shift, "nonlinear", actual
            )
            if model == r.model:
                assert change.distance <= 0.5 and abs(actual) <= tol
            if sd == 0.005 and tol == 0.0005 and model == "QE + QSS":
                assert change.distance < 0.5 and abs(actual) > tol


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    check()
