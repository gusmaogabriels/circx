"""Synthetic mobile gas, two immobile intermediates and an integrated product.

Run with JAX_ENABLE_X64=1. All inventories are per fixed reference amount.
One metre periodic domain, one second record, unity reference inventory in mol.
"""

from dataclasses import dataclass
from functools import lru_cache

import jax
import numpy as np
from jax.scipy.linalg import expm

import circx as cx

SPEED, DISPERSION = 0.4, 0.002
STARTS = np.arange(10) * 0.1
EPS = 1e-5
CANDIDATES = ("QE + QSS", "QE", "QSS")


def generator(p):
    # Fit a common log multiplier on the two irreversible reactions.
    # A(g) <-> B*, B* -> C*, C* -> accumulated P. Dilute linear limit.
    k = np.exp(p)
    return np.array([[-40, 80, 0, 0], [40, -80 - k, 0, 0], [0, k, -100 * k, 0], [0, 0, 100 * k, 0]])


def projection(model):
    # Share the conserved pool in the ratios B=A/2, C=B/100 when requested.
    out = np.eye(4)
    if model != "full":
        pool = slice(0 if "QE" in model else 1, 3 if "QSS" in model else 2)
        ratios = np.array([1.0, 0.5, 0.005])[pool]
        out[pool, pool] = ratios[:, None] / ratios.sum()
    return out


def initial(x):
    return (0.2 + 0.08 * np.cos(2 * np.pi * x))[:, None] * np.array([1.0, 0.5, 0.005, 0])


@dataclass(frozen=True)
class Trial:
    record: np.ndarray
    extent: float
    exchange: float
    accumulation: float
    substeps: int
    history: np.ndarray


@lru_cache(maxsize=64)
def run(nx, nt, model, p):
    y = initial(np.arange(nx) / nx)
    P = projection(model)
    half = P @ np.asarray(expm(P @ generator(p) @ P / (2 * nt))) @ P
    history = [y]
    substeps = 0
    for _ in range(nt):
        y = np.einsum("ij,kj->ik", y, half)
        gas = cx.adaptive_transport(
            y[:, :1],
            None,
            SPEED * nx / nt,
            np.array([DISPERSION * nx**2 / nt]),
            np.ones(1),
            scheme="upwind2",
        )
        if not gas.success:
            raise ArithmeticError("transport failed")
        substeps += int(gas.steps)
        y[:, 0] = np.asarray(gas.state)[:, 0]
        history.append(np.einsum("ij,kj->ik", y, half))
        y = history[-1]
    states = np.array(history)
    if states.min() < 0 or states[:, :, 0].max() >= 1:
        raise ArithmeticError("invalid inventory")
    np.testing.assert_allclose(states.sum(axis=2).mean(axis=1), 0.301, atol=2e-12, rtol=0)
    a, b, c, _ = states.transpose(2, 0, 1)
    if "QE" in model:
        np.testing.assert_allclose(a, 2 * b, rtol=0, atol=2e-14)
    if "QSS" in model:
        np.testing.assert_allclose(b, 100 * c, rtol=0, atol=2e-14)
    exchange = abs(40 * a - 80 * b) / (40 * a + 80 * b)
    accumulation = abs(b - 100 * c) / (b + 100 * c)
    # Two calibrated probes at x=0, each with an independent unknown offset.
    t = np.linspace(0, 1, nt + 1)
    readings = np.concatenate(
        [
            np.einsum("ij,j->i", cx.exposure_weights(t, STARTS, w), v[:, 0])
            for w, v in [(0.02, a), (0.05, b)]
        ]
    )
    return Trial(readings, y[:, 3].mean(), exchange.max(), accumulation.max(), substeps, states)


@dataclass(frozen=True)
class Fit:
    trial: Trial
    jacobian: np.ndarray
    gradient: np.ndarray


@lru_cache(None)
def simulate(nx, nt, model="full"):
    base, minus, plus = [run(nx, nt, model, p) for p in (0.0, -EPS, EPS)]
    jac = np.column_stack(
        ((plus.record - minus.record) / (2 * EPS), np.repeat(np.eye(2), len(STARTS), axis=0))
    )
    gradient = np.array([(plus.extent - minus.extent) / (2 * EPS), 0.0, 0.0])
    return Fit(base, jac, gradient)


def screened(model, horizon=0.1):
    def replay(nx, nt, full):
        # User-specified slow timescale. Test both local balance and relaxation.
        if "QE" in model and (full.trial.exchange > 0.05 or (40 + 80) * horizon < 8):
            return None
        if "QSS" in model and (full.trial.accumulation > 0.05 or 100 * horizon < 8):
            return None
        return simulate(nx, nt, model)

    return replay


def resolve(sd, tolerance, jacobian_atol=None):
    return cx.resolve_experiment(
        simulate,
        lambda f: f.trial.record,
        grid=(8, 8),
        limits=(512, 512),
        consecutive=2,
        budget=0.5,
        sigma=sd,
        target=lambda f: (f.jacobian, f.trial.extent, f.gradient),
        target_atol=tolerance,
        jacobian_atol=jacobian_atol,
        reductions={m: screened(m) for m in CANDIDATES},
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    for sd, tolerance, sensitivity in [
        (0.005, 0.002, None),
        (0.005, 0.0005, None),
        (0.005, 0.0005, 1e-4),
        (0.0005, 0.0005, None),
    ]:
        result = resolve(sd, tolerance, sensitivity)
        print(
            "SD",
            sd,
            "extent tolerance",
            tolerance,
            "sensitivity tolerance",
            sensitivity,
            result.reason,
            result.grid,
            result.model,
            flush=True,
        )
        print("base grid, check, model, fractions of reading, extent and sensitivity budgets")
        for row in result.checks:
            print(
                row.grid,
                row.axis,
                row.model,
                round(row.reading, 4),
                round(row.target, 4),
                round(row.sensitivity, 4),
            )
        if result.success:
            trial = result.solution.trial
            print("mol P", trial.extent, "transport steps", trial.substeps)
