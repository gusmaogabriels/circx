"""CPU test with the generic two-gas adsorption fixture."""

from time import perf_counter as now
from scipy.optimize import least_squares
import scipy
import numpy as np, jax, jax.numpy as j
from tests.test_guarded_rates import adsorption
from tests.test_finite_inventory import compile_finite
from circx import compile_residual_jacobian
import circx, sys

jax.config.update("jax_enable_x64", True)
print("circx", circx.__version__, "python", sys.version, "jax", jax.__version__, jax.devices())


def main():
    m, b, g, o = adsorption()
    n = 8
    m.activity_basis = "mole_fraction"
    g.n_nodes = n
    g.spacing = lambda length: length / (n - 1)
    g.convection = "upwind2"
    o.update(
        P_half=np.zeros((2, n - 1, n - 1)),
        q_half=np.zeros((2, n - 1)),
        gradient=np.zeros((n - 1, n)),
        dispersion=[0.001, 0.002],
    )
    solve, _ = compile_finite(m, b, g, o, velocity="psu-variable", transport_substeps=1)
    feed = j.array([[0.0, 0.0]] * 32 + [[0.2, 0.11]] * 112 + [[0.01, 0.02]] * 48)
    initial = (j.full((n, 1), 0.29), j.tile(j.array([0.07, 0.1]), (n - 1, 1)))
    p = np.zeros(3)

    def residual(p, x, t, c):
        gas, theta, worst = solve(j.array([7.0, 1.0]) * j.exp(p[:2]), x * j.exp(p[2]), t, c)
        values = j.concatenate((gas.ravel(), theta.ravel()))
        return j.where(worst <= 1e-10, values, j.nan)

    print("scipy", scipy.__version__)
    truth = np.array([0.13, -0.27, 0.1])
    p0 = np.array([-0.27, 0.50, -0.14])
    target = jax.block_until_ready(jax.jit(residual)(truth, feed, *initial))

    def prediction(z, x, t, c, y):
        return residual(z, x, t, c) - y

    f, jac = jax.jit(prediction), jax.jit(jax.jacfwd(prediction))
    const = (feed, *initial, target)
    pair = compile_residual_jacobian(prediction)

    def new_bind():
        return pair.bind(*const)

    def old_bind():
        return (lambda z: np.array(f(z, *const))), (lambda z: np.array(jac(z, *const)))

    bounds = (np.full(3, -0.7), np.full(3, 0.7))

    def fit(bind):
        tick = now()
        fun, mat = bind()
        out = least_squares(
            fun, p0, jac=mat, bounds=bounds, xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=40
        )
        return out, (now() - tick) * 1e3

    for bind in (old_bind, new_bind):
        out, t = fit(bind)
        print(
            bind.__name__,
            "first ms",
            t,
            "x",
            out.x,
            "cost",
            out.cost,
            "g",
            out.optimality,
            "nfev/njev",
            out.nfev,
            out.njev,
        )
        assert out.success
    gen = np.random.default_rng(5237)
    runs = {a.__name__: [] for a in [new_bind, old_bind]}
    for _ in range(9):
        for bind in gen.permutation([old_bind, new_bind]):
            out, t = fit(bind)
            runs[bind.__name__].append(t)
            assert out.success and out.optimality < 1e-10
            np.testing.assert_allclose(out.x, truth, atol=1e-8, rtol=0)
    for label, t in runs.items():
        print("fit ms p25/median/p75", label, np.quantile(t, [0.25, 0.5, 0.75]))
    print("speedup", np.median(runs["old_bind"]) / np.median(runs["new_bind"]))
    times = {a.__name__: [] for a in [new_bind, old_bind]}
    for _ in range(9):
        points = gen.normal(size=(8, 3)) * 0.12
        for bind in gen.permutation([old_bind, new_bind]):
            fn, _ = bind()
            tick = now()
            for pt in points:
                fn(pt)
            times[bind.__name__].append((now() - tick) * 1e3 / len(points))
    for label, t in times.items():
        print("residual-only ms p25/median/p75", label, np.quantile(t, [0.25, 0.5, 0.75]))
    print("residual-only speedup", np.median(times["old_bind"]) / np.median(times["new_bind"]))
    print("PASS")


if __name__ == "__main__":
    main()
