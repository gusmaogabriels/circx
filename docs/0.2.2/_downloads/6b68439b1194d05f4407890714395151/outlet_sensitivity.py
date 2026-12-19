"""Synthetic axial transport comparison for circx 0.2.2. No external data.

Run with Python 3.12, JAX 0.8.2 and x64 on CPU. See the CircX manual for
the equations, reference refinement and interpretation of the outlet controls.
"""

import argparse
import csv
import platform
from importlib.metadata import version
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import circx as cx

WAVES = {
    "pulse": ([0, 64, 68, 320, 324, 2000], [1, 1, 3, 3, 1, 1]),
    "switch": (
        [0, 120, 128, 270, 278, 480, 488, 600, 608, 2000],
        [1, 1, 0.25, 0.25, 1, 1, 2, 2, 1, 1],
    ),
}
SCHEMES = ("smooth_muscl", "muscl_outlet", "weno5z", "oweno3", "smooth_koren")
# Spatial intervals (the inlet adds one node), steps per millisecond.
FOCUS = (320, 2)
SWEEP = [
    (160, 1),
    (320, 1),
    (320, 4),
    (320, 8),
    (640, 4),
    (640, 8),
    (640, 16),
    (1280, 8),
    (1280, 16),
    (1280, 32),
]


def feed(wave, m):
    return jnp.asarray(np.interp(np.arange(2000 * m + 1) / m, *WAVES[wave]) / 16)


def reference(wave, n, m):
    """Unsplit method of lines. No CircX operators or limiter in this solve."""
    h = 0.001 / m
    inlet = feed(wave, m)
    # Extrapolate to two right ghost points with a degree-five polynomial
    # through the last five samples and zero first derivative at the exit.
    powers = np.array([0, 2, 3, 4, 5])
    ghosts = jnp.asarray(
        (np.arange(1, 3)[:, None] ** powers) @ np.linalg.inv((-np.arange(5)[:, None]) ** powers)
    )

    def run(q, values):
        def rhs(state, boundary):
            y, theta = state
            # Extrapolate one left ghost from the inlet and five interior nodes.
            left = 6 * boundary + jnp.array([-15.0, 20.0, -15.0, 6.0, -1.0]) @ y[:5]
            ext = jnp.concatenate((jnp.stack((left, boundary)), y, ghosts @ y[-5:][::-1]))
            a, b, c, d, e = ext[:-4], ext[1:-3], ext[2:-2], ext[3:-1], ext[4:]
            grad = ((a - 8 * b + 8 * d - e) * (n / 12)).at[-1].set(0.0)
            lap = (-a + 16 * b - 30 * c + 16 * d - e) * (n**2 / 12)
            rate = jnp.exp(q) * (256 * y * (1 - theta) - 16 * theta)
            return jnp.stack((lap / 400 - 0.9375 * grad / (1 - y) ** 2 - 0.02 * rate, rate))

        def step(state, ends):
            start, end = ends
            middle = (start + end) / 2
            k1 = rhs(state, start)
            k2 = rhs(state + h * k1 / 2, middle)
            k3 = rhs(state + h * k2 / 2, middle)
            k4 = rhs(state + h * k3, end)
            state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            return state, state[0, -1]

        initial = jnp.stack((jnp.full(n, 1 / 16), jnp.full(n, 0.5)))
        return jax.lax.scan(step, initial, (values[:-1], values[1:]))[1][m - 1 :: m]

    values, tangent = jax.jit(lambda v: jax.jvp(lambda q: run(q, v), (0.0,), (1.0,)))(inlet)
    if not bool(jnp.all(jnp.isfinite(tangent) & (values >= 0) & (values < 1))):
        raise ArithmeticError("invalid reference")
    return np.asarray(values), np.asarray(tangent), jax.jit(lambda q: run(q, inlet))


def donor_exit(y, inlet, co, fo, scheme):
    """Diagnostic only. Keep the interior reconstruction and undo the exit correction.

    This uses a private stage function pinned to 0.2.2. Require inactive
    correction factors and check both modified RK2 stages. Equal changes to
    the two terminal face fluxes leave the outlet half-cell unchanged.
    """
    from circx.core.integration.transport import stage

    def euler(x):
        z, ok, net, factors = stage(x, inlet, co, fo, jnp.ones(2), 0.9375, scheme=scheme)
        donor = co * x[-2] * (0.9375 / (1 - x[-2].sum()))
        z = z.at[-2].add(net[-1] - donor)
        valid = (
            ok
            & jnp.all(factors == 1)
            & jnp.all(z >= 0)
            & jnp.all(z.sum(axis=1) < 1)
            & (
                2
                * (
                    co * 0.9375 / (1 - jnp.maximum(x.sum(axis=1).max(), inlet.sum())) ** 2
                    + fo.max()
                )
                <= 0.85
            )
        )
        return z, valid, net[0] - donor

    a, ok_a, flux_a = euler(y)
    b, ok_b, flux_b = euler(a)
    return (y + b) / 2, ok_a & ok_b, (flux_a + flux_b) / 2


def simulate(wave, n, m, scheme, control=False):
    """One fixed RK2 step per transport half and an exact local BE root."""
    dt = 0.001 / m
    co, fo = dt * n / 2, jnp.full(2, dt * n * n / 800)
    volume = jnp.ones(n).at[-1].set(0.5)
    # The second gas stays identically zero.
    values = jnp.stack((feed(wave, m), jnp.zeros(2000 * m + 1)), axis=1)

    def move(y, inlet):
        if control:
            return donor_exit(y, inlet, co, fo, scheme)
        r = cx.replay_transport(
            y, inlet, co, fo, jnp.ones(2), 0.9375, scheme=scheme, schedule=jnp.ones(1)
        )
        return r.state, r.success, r.boundary_transfer

    def run(q, inputs):
        a, d = 256 * dt * jnp.exp(q), 16 * dt * jnp.exp(q)

        def step(state, mid):
            y, theta = state
            first, ok_a, flow_a = move(y, mid)
            # During reaction y + .02 theta is conserved. Take the smaller
            # root of .02 a u² - b u + theta + a p = 0 without subtracting roots.
            p = first[:, 0] + 0.02 * theta
            b = 1 + a * (p + 0.02) + d
            c = theta + a * p
            u = 2 * c / (b + jnp.sqrt(b * b - 4 * a * 0.02 * c))
            gas = first.at[:, 0].set(p - 0.02 * u)
            z, ok_b, flow_b = move(gas, mid)
            change = (z - y).at[:, 0].add(0.02 * (u - theta))
            balance = volume @ change - flow_a - flow_b
            residual = u - theta - (a * gas[:, 0] * (1 - u) - d * u)
            defect = jnp.maximum(jnp.max(abs(balance)), jnp.max(abs(residual)))
            ok = (
                ok_a
                & ok_b
                & jnp.all((u >= 0) & (u <= 1))
                & jnp.all(gas >= 0)
                & jnp.all(gas.sum(axis=1) < 1)
            )
            return (z, u), (z[-1, 0], jnp.where(ok, defect, jnp.inf))

        initial = jnp.tile(inputs[0], (n, 1)), jnp.full(n, 0.5)
        _, (outlet, defects) = jax.lax.scan(step, initial, (inputs[:-1] + inputs[1:]) / 2)
        return outlet[m - 1 :: m], defects.max()

    @jax.jit
    def forward(inputs):
        return jax.jvp(lambda q: run(q, inputs), (0.0,), (1.0,), has_aux=True)

    y, tangent, worst = map(np.asarray, forward(values))
    if not (worst <= 1.0e-10 and np.isfinite(y).all() and np.isfinite(tangent).all()):
        raise ArithmeticError((wave, n, m, scheme, control, worst))
    if (n, m) == FOCUS and not control:
        solve = jax.jit(run)
        h = 1.0e-5
        plus, hi = solve(h, values)
        minus, lo = solve(-h, values)
        mismatch = percent(np.asarray((plus - minus) / (2 * h)), tangent)
        print(f"{wave} {scheme} discrete FD discrepancy {mismatch:.3g}%")
        if not (float(hi) <= 1.0e-10 and float(lo) <= 1.0e-10 and mismatch < 0.001):
            raise ArithmeticError((scheme, hi, lo, mismatch))
    return y, tangent, float(worst)


def percent(estimate, target, offset=0.0):
    norm = np.linalg.norm(target - offset)
    if not (norm > 0 and np.isfinite(norm)):
        raise ArithmeticError("degenerate reference norm")
    return 100 * np.linalg.norm(estimate - target) / norm


def compare(wave, full, directory):
    coarse, coarse_d, primal = reference(wave, 1280, 32)
    h = 0.002
    # Four primal solves, independent of the automatic differentiation path.
    fd = np.asarray((8 * (primal(h) - primal(-h)) - (primal(2 * h) - primal(-2 * h))) / (12 * h))
    mismatch = percent(fd, coarse_d)
    if not np.isfinite(mismatch) or mismatch >= 1.0e-4:
        raise ArithmeticError(("reference finite difference error (%)", mismatch))
    if wave == "pulse":
        ref, ref_d, _ = reference(wave, 2560, 64)
    else:
        ref, ref_d = coarse, coarse_d
    print(f"{wave} reference FD discrepancy {mismatch:.3g}%")
    if wave == "pulse":
        print(
            f"Reference refinement, gas {percent(coarse, ref, 1 / 16):.4g}%, "
            f"sensitivity {percent(coarse_d, ref_d):.4g}%"
        )
    np.savez(
        directory / f"{wave}-reference.npz",
        time_ms=np.arange(1, 2001),
        outlet=ref,
        sensitivity=ref_d,
        fd_1281=fd,
    )
    grids = [FOCUS] + (SWEEP if full and wave == "pulse" else [])
    for n, m in grids:
        variants = [(s, False) for s in SCHEMES]
        if (n, m) == FOCUS:
            variants.extend((s, True) for s in ("muscl_outlet", "weno5z"))
        for scheme, control in variants:
            y, tangent, defect = simulate(wave, n, m, scheme, control)
            name = scheme + "_oldface" if control else scheme
            if scheme == "smooth_muscl":
                baseline = np.stack((y, tangent))
            if scheme == "muscl_outlet" and control:
                np.testing.assert_allclose(np.stack((y, tangent)), baseline, rtol=0, atol=1.0e-10)
            np.savez(
                directory / f"{wave}-{name}-{n + 1}-{m}.npz",
                time_ms=np.arange(1, 2001),
                outlet=y,
                sensitivity=tangent,
            )
            error = percent(tangent, ref_d)
            print(f"{wave} {n + 1} nodes {1 / m:g} ms {name} sensitivity error {error:.6g}%")
            yield dict(
                waveform=wave,
                nodes=n + 1,
                dt_ms=1 / m,
                scheme=name,
                outlet_error_pct=percent(y, ref, 1 / 16),
                outlet_sensitivity_error_pct=error,
                outlet_sensitivity_error_vs_1281_fd_pct=percent(tangent, fd),
                max_defect=defect,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="include a second waveform and grid sweep"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("build/outlet"), help="new directory for CSV and traces"
    )
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if version("circx") != "0.2.2":
        raise RuntimeError("The outlet diagnostic requires circx==0.2.2")
    print(
        f"Python {platform.python_version()}, circx {version('circx')}, JAX {jax.__version__}, NumPy {np.__version__}, {jax.devices()[0]}"
    )
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "results.csv").open("w", newline="") as stream:
        writer = None
        for wave in WAVES if args.full else ("pulse",):
            for row in compare(wave, args.full, args.output):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()


if __name__ == "__main__":
    main()
