"""Synthetic experiment with two parallel paths, two offsets and a hidden extent.

Run python -m examples.instrument_fit. All values are illustrative.
"""

import numpy as np
import jax
import jax.numpy as jnp
import circx as cx

# A* -> P(g) + *  or  A* -> Q(g) + *. One micromole initially.
# A gas instrument responds equally to both products. A second is selective for P.
# Assume fixed total gas inventory and a linear calibration of 100 ppm per micromole.
STARTS = (np.arange(0, 1.99, 0.1), np.arange(0.025, 1.90, 0.2))
WIDTHS = (0.04, 0.125)
SD = np.repeat([1.0, 2.0], [len(x) for x in STARTS])
PARAMETERS = np.array([np.log(1.5), np.log(0.5), 0.0, 0.0])


def exact(p):
    k, h = np.exp(p[:2])

    def progress(t, w):
        return 1 + np.exp(-(k + h) * t) * np.expm1(-(k + h) * w) / ((k + h) * w)

    total = 100 * progress(STARTS[0], WIDTHS[0]) + p[2]
    selective = 100 * k / (k + h) * progress(STARTS[1], WIDTHS[1]) + p[3]
    return np.r_[total, selective], k / (k + h) * (-np.expm1(-2 * (k + h)))


def sample(grid):
    weights = [jnp.asarray(cx.exposure_weights(grid, t, w)) for t, w in zip(STARTS, WIDTHS)]
    batch = cx.ODEProblem(lambda t, x, k: -k.sum() * x, jnp.ones(1))
    model = cx.with_integrals(batch, lambda t, x, k: k * x[0], jnp.zeros(2))

    def readings(p):
        run = cx.simulate(model, jnp.exp(p[:2]), grid=grid)
        a, b = run.states[:, 1:].T
        y = jnp.concatenate(
            [100 * (weights[0] @ (a + b)) + p[2], 100 * (weights[1] @ a) + p[3], a[-1:]]
        )
        return jnp.where(run.success, y, jnp.nan)

    y = np.asarray(readings(PARAMETERS))
    if not np.isfinite(y).all():
        return None
    J = np.asarray(jax.jacfwd(readings)(PARAMETERS))
    return y[:-1], J[:-1], y[-1], J[-1]


def refit(grid, truth):
    # Independent closed recurrence for backward Euler, including the exact
    # discrete cumulative extents. Fit both baseline offsets with both rates.
    W = [cx.exposure_weights(grid, t, w) for t, w in zip(STARTS, WIDTHS)]

    def forward(p):
        k, h = jnp.exp(p[:2])
        decay = jnp.cumprod(1 / (1 + (k + h) * jnp.diff(grid)))
        progress = 1 - jnp.concatenate((jnp.ones(1), decay))
        first = progress * k / (k + h)
        return jnp.concatenate((
            100 * (W[0] @ progress) + p[2],
            100 * (W[1] @ first) + p[3],
        )), first[-1]

    def loss(p, data):
        return 0.5 * jnp.sum(((forward(p)[0] - data) / SD) ** 2)

    fit = cx.hybrid_minimizer(loss)(jnp.asarray(PARAMETERS), truth)
    if not np.isfinite(fit).all():
        raise RuntimeError("nonstationary instrument fit")
    return np.asarray(fit), float(forward(fit)[1])


def main():
    jax.config.update("jax_enable_x64", True)
    truth, true_extent = exact(PARAMETERS)
    plans = {}

    def solve(nodes):
        plans[len(nodes)] = sample(nodes)
        return plans[len(nodes)]

    def observe(sol, idx):
        return sol[0]

    def target(sol, idx):
        return sol[1:]

    args = dict(grid=np.linspace(0.0, 2.0, 17), sigma=SD, budget=0.25, max_refinements=9)
    plan = cx.refine_measurements(
        solve, observe, target=target, target_atol=0.001, noise_radius=1.0, rcond=1.0e-10, **args
    )
    if not plan.success:
        raise ArithmeticError(plan.reason)
    for idx, label in [(slice(0, len(STARTS[0])), "total only"), (slice(None), "both")]:
        y, J, amount, g = plan.solution
        change = cx.measurement_change(
            truth[idx],
            y[idx],
            sigma=SD[idx],
            jacobian=J[idx],
            target_gradient=g,
            target_change=amount - true_extent,
            rcond=1e-10,
        )
        print(
            label,
            "rank",
            change.rank,
            "extent estimable",
            change.estimable,
            "local extent SD in micromoles",
            change.target_sd,
        )
        assert change.estimable == (label == "both")
    print(
        "intervals, joint distance, predicted extent shift, refitted extent shift, fitted k1, fitted k2"
    )
    for size, (y, J, amount, g) in plans.items():
        grid = np.linspace(0.0, 2.0, size)
        info = cx.measurement_change(
            truth, y, sigma=SD, jacobian=J, target_gradient=g, target_change=amount - true_extent
        )
        p, estimate = refit(grid, truth)
        print(size - 1, info.distance, info.target_shift, estimate - true_extent, *np.exp(p[:2]))
    assert info.distance < args["budget"]
    np.testing.assert_allclose(np.exp(p[:2]), np.exp(PARAMETERS[:2]), rtol=0.002)
    assert abs(estimate - true_extent) < 0.001
    assert abs(info.target_shift - (estimate - true_extent)) < 1e-5
    print("accepted", len(plan.grid) - 1, "intervals; analytic extent", true_extent, "micromoles")


if __name__ == "__main__":
    main()
