"""Compare physical and centered fits of synthetic first-order conversions.

Run JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONPATH=src python benchmarks/inverse/scaling.py
H in J/mol, S in J/(mol K), dimensionless gain, k = nu exp(S/R - H/RT) in /s.
The centered barrier and offset use nu as rate unit. Observations have
independent known Gaussian errors. Each chart uses the same numerical trust
radius. A callback stops at a common physical Newton decrement below 1e-6.
One shared noise pattern isolates design effects. Wall times include the
stopping checks and are descriptive single passes after warming the derivatives.
The reported condition numbers use the whitened signal Jacobian at truth.
The local covariances use the observed Hessian at each fit. No holdout data
enter the fit or stopping rule.
"""

import json
from itertools import product
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import scipy
from scipy.optimize import minimize

from circx.mkm.scaling import centered_log_rate, reference_temperature

R = 8.314462618
TRUTH = np.array([52000.0, 10.0, 1.03])
TEST = np.array([[400.0, 440.0, 480.0], [1.0, 0.5, 0.1]])


def signal(q, design, ref, nu, batch, chart):
    a, b, gain = q
    a = jnp.where(chart == 1, a * 1000, a)
    T, time = design
    log_rate = jnp.where(chart == 2, centered_log_rate(b, a, T, ref), (b - a / T) / R)
    exposure = nu * time * jnp.exp(log_rate)
    return gain * jnp.where(batch, -jnp.expm1(-exposure), exposure / (1 + exposure))


def loss(q, design, ref, nu, batch, chart, y, sigma):
    z = (signal(q, design, ref, nu, batch, chart) - y) / sigma
    return z @ z / 2


@jax.jit
def terms(q, *args):
    return loss(q, *args), jax.grad(loss)(q, *args), jax.hessian(loss)(q, *args)


def solve(start, M, chart, inputs, y, noise):
    raw = (*inputs, 0, y, noise)
    args = (*inputs, chart, y, noise)
    q0 = np.linalg.solve(M, start)

    def evaluate(q):
        return tuple(map(np.asarray, terms(q, *args)))

    f, g, h = map(np.asarray, terms(start, *raw))
    for a, b in zip(evaluate(q0), (f, M.T @ g, M.T @ h @ M), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)

    def check(q):
        v, g, h = map(np.asarray, terms(M @ q, *raw))
        try:
            dec = float(np.linalg.norm(np.linalg.solve(np.linalg.cholesky(h), g)))
        except np.linalg.LinAlgError:
            dec = np.inf
        return float(v), dec

    def gate(q):
        if check(q)[1] < 1e-6 and q[2] > 0:
            raise StopIteration

    t = perf_counter()
    result = minimize(
        lambda q: evaluate(q)[:2],
        q0,
        method="trust-exact",
        jac=True,
        hess=lambda q: evaluate(q)[2],
        callback=gate,
        options={"gtol": 0.0, "maxiter": 60},
    )
    elapsed = perf_counter() - t
    p = M @ result.x
    v, dec = check(result.x)
    test = signal(p, TEST, *inputs[1:], 0)
    accepted = bool(dec < 1e-6 and p[2] > 0 and np.isfinite(v))
    # Full-rank interior fits only. M maps perturbations to common physical units.
    cov = M @ np.linalg.solve(evaluate(result.x)[2], M.T) if accepted else None
    return dict(
        iterations=int(result.nit),
        seconds=elapsed,
        loss=v,
        decrement=dec if np.isfinite(dec) else None,
        accepted=accepted,
        covariance=cov.tolist() if accepted else None,
        p=p.tolist(),
        test=test.tolist(),
    )


def compare(batch, nu, noise, dt, offset):
    temps = np.array([420.0 - dt, 420.0, 420.0 + dt])
    tr = reference_temperature(temps)
    maps = [
        np.eye(3),
        np.diag([1000.0, 1.0, 1.0]),
        np.array([[R * tr, 0, 0], [R, R, 0], [0, 0, 1.0]]),
    ]
    design = np.array([np.repeat(temps, 3), np.tile([0.2, 1.0, 5.0], 3)])
    start = TRUTH + offset
    inputs = design, tr, nu, batch
    clean = signal(TRUTH, *inputs, 0)
    y = np.asarray(clean) + noise * np.random.default_rng(187).normal(size=9)
    J = np.asarray(jax.jacfwd(signal)(TRUTH, *inputs, 0)) / noise
    ranks = [int(np.linalg.matrix_rank(J @ M)) for M in maps]
    row = dict(
        reactor="batch" if batch else "CSTR",
        nu=nu,
        noise=noise,
        spread=dt,
        start=start.tolist(),
        ranks=ranks,
    )
    if dt == 0:
        assert ranks == [2] * 3
        alt = TRUTH + np.array([4200.0, 10.0, 0.0])
        np.testing.assert_allclose(signal(alt, *inputs, 0), clean)
        gap = abs(signal(alt, TEST, tr, nu, batch, 0) - signal(TRUTH, TEST, tr, nu, batch, 0))
        row["unidentified_test_gap"] = float(gap.max())
        assert row["unidentified_test_gap"] > 1e-4
        return row
    assert ranks == [3] * 3
    row["condition"] = [float(np.linalg.cond(J @ M)) for M in maps]
    fits = [solve(start, M, i, inputs, y, noise) for i, M in enumerate(maps)]
    row["fits"] = fits
    if all(f["accepted"] for f in fits):
        reference = np.array(fits[0]["covariance"])
        sd = np.sqrt(np.diag(reference))
        for f in fits[1:]:
            drift = (np.array(f["covariance"]) - reference) / np.outer(sd, sd)
            np.testing.assert_allclose(drift, 0, atol=1e-5)
            np.testing.assert_allclose(f["loss"], fits[0]["loss"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(f["p"], fits[0]["p"], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(f["test"], fits[0]["test"], atol=1e-6, rtol=0)
    return row


def main():
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise RuntimeError("use CPU and JAX x64")
    print(
        json.dumps(
            dict(
                jax=jax.__version__,
                numpy=np.__version__,
                scipy=scipy.__version__,
                charts=["J/mol", "kJ/mol", "centered"],
                parameters=["H_J_mol", "S_J_mol_K", "gain"],
            )
        )
    )
    t = perf_counter()
    fits = []
    for batch, nu in product([False, True], [1e6, 1e7]):
        print(json.dumps(compare(batch, nu, 0.001, 0.0, [0.0, 0.0, 0.0])))
        starts = [[3000.0, 5.0, -0.08], [0.0, 0.0, 0.05], [-10000.0, -20.0, 0.1]]
        for noise, dt, start in product([0.001, 0.01], [40.0, 5.0], starts):
            row = compare(batch, nu, noise, dt, start)
            print(json.dumps(row, allow_nan=False))
            fits.append(row["fits"])
    stats = {
        key: np.array([[f[key] for f in case] for case in fits]).sum(axis=0).tolist()
        for key in ["accepted", "iterations", "seconds"]
    }
    pairs = [case for case in fits if all(f["accepted"] for f in case)]
    delta = np.array([c[2]["iterations"] - c[1]["iterations"] for c in pairs])
    stats["centered_vs_kJ"] = dict(
        fewer=int(sum(delta < 0)), equal=int(sum(delta == 0)), more=int(sum(delta > 0))
    )
    print(json.dumps(dict(stats, cases=len(fits), total_seconds=perf_counter() - t)))


if __name__ == "__main__":
    main()
