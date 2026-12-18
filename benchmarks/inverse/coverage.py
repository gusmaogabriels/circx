"""Seeded CPU check of local physical uncertainty against repeated experiments.

Run with JAX_ENABLE_X64=1 PYTHONPATH=src python benchmarks/inverse/coverage.py
from a checkout. Append --trials 100 --draws 99 for a smoke test.

Each experiment has equal independent replicates of a zero-time
gain calibration and two later decay measurements, with common Gaussian noise.
The initial amount is fixed at one. The likelihood uses detector units, not logs
of the readings. All three positive parameters are fitted in natural log units.
Reported intervals concern k in 1/s. The LR threshold and Wald limits are
asymptotic. The bootstrap uses percentile limits from full synthetic refits.
All methods use the same interior outer fits. The benchmark records boundary
exclusions separately and keeps zero-rate bootstrap draws. Wilson limits describe
Monte Carlo precision for a given procedure. Procedures share the same data, so
these limits cannot test pairwise differences. No model selection is performed.
"""

import argparse
import json
import platform

import jax
import jax.numpy as jnp
import numpy as np
import scipy
from scipy.stats import norm

from circx import physical_uncertainty

TIMES = np.arange(3.0)
Z = norm.ppf(0.975)
RCOND = 1e-7


def nll(q, y):
    """Summed normalized Gaussian negative log likelihood."""
    k, gain, sigma = jnp.exp(q)
    residual = (y - gain * jnp.exp(-k * TIMES)) / sigma
    return 0.5 * jnp.sum(residual**2 + 2 * q[2] + jnp.log(2 * jnp.pi))


derivatives = jax.jit(jax.vmap(lambda q, y: (jax.grad(nll)(q, y), jax.hessian(nll)(q, y))))


def conditional(y, z):
    """Exact nuisance MLEs at fixed z = exp(−k × 1 s)."""
    design = np.stack([np.ones_like(z), z, z**2], axis=-1)
    gain = (y.mean(axis=-2) * design).sum(axis=-1) / (design**2).sum(axis=-1)
    residual = y - (gain[..., None] * design)[..., None, :]
    return gain, np.mean(residual**2, axis=(-2, -1))


def fit(y):
    # For group means a,b,c, maximize (a+bz+cz²)/sqrt(1+z²+z⁴).
    # Its derivative has numerator b(1-z⁴)+(2c-a)z+(c-2a)z³.
    # For a,b>0 and c<a the numerator is strictly concave on (0,1),
    # changing sign exactly once. For c>=a it stays positive up to z=1.
    a, b, c = np.moveaxis(y.mean(axis=-2), -1, 0)
    lo, hi = np.zeros_like(a), np.ones_like(a)
    for _ in range(54):
        z = (lo + hi) / 2
        positive = b * (1 - z**4) + z * ((2 * c - a) + (c - 2 * a) * z**2) > 0
        lo, hi = np.where(positive, z, lo), np.where(positive, hi, z)
    z = np.where(c >= a, 1.0, (lo + hi) / 2)
    gain, variance = conditional(y, z)
    params = np.stack([-np.log(z), gain, np.sqrt(variance)], axis=-1)
    # Restrict to the proven root case with positive gain throughout [0, 1].
    bad = (a <= 0) | (b <= 0) | (a + b + c <= 0) | (gain <= 0) | (variance <= 0)
    return params, bad | ~np.isfinite(params).all(axis=-1)


def profile(y, p):
    """Invert 2 delta NLL = n log(RSS_fixed/RSS_hat), profiling gain AND noise."""
    center = np.exp(-p[:, 0])
    cutoff = p[:, 2] ** 2 * np.exp(Z**2 / y[0].size)
    ends = []
    for edge in (1.0, 0.0):
        inside, outside = center.copy(), np.full_like(center, edge)
        reaches_edge = conditional(y, outside)[1] <= cutoff
        for _ in range(52):
            mid = (inside + outside) / 2
            ok = conditional(y, mid)[1] <= cutoff
            inside, outside = np.where(ok, mid, inside), np.where(ok, outside, mid)
        gain, variance = conditional(y, inside)
        np.testing.assert_allclose(variance[~reaches_edge], cutoff[~reaches_edge], rtol=1e-10)
        if np.any(gain <= 0):
            raise ValueError("profile crossed gain boundary")
        ends.append(np.where(reaches_edge, 0 if edge else np.inf, -np.log(inside)))
    return np.array(ends)


def bootstrap(rng, p, reps, draws):
    """Preserve k=0 draws. Reject a whole interval on unsupported inner data."""
    lower, upper, spread = np.full((3, len(p)), np.nan)
    bad_count = boundary_count = 0
    for i in range(0, len(p), 64):
        idx = slice(i, i + 64)
        k, gain, sigma = p[idx].T[:, :, None, None, None]
        y = gain * np.exp(-k * TIMES) + sigma * rng.normal(size=(len(k), draws, reps, 3))
        estimates, bad = fit(y)
        bad_count += int(bad.sum())
        rate = estimates[..., 0]
        boundary_count += int(((rate == 0) & ~bad).sum())
        rate[bad.any(axis=1)] = np.nan
        lower[idx], upper[idx] = np.quantile(rate, [0.025, 0.975], axis=1)
        spread[idx] = rate.std(axis=1, ddof=1)
    return (
        np.array([lower, upper]),
        spread,
        dict(attempted=len(p) * draws, failed=bad_count, boundary=boundary_count),
    )


def information(p, reps):
    # Expected Fisher equals mean-response GN plus 2n for log sigma.
    k, gain, sigma = p
    signal = gain * np.exp(-TIMES * k)
    w = np.column_stack((-TIMES * k * signal, signal, np.zeros(3))) / sigma
    fisher = reps * (w.T @ w)
    fisher[2, 2] = 2 * reps * len(TIMES)
    return fisher


def local(y, p):
    scores, hessians = map(np.asarray, derivatives(np.log(p), y))
    n = y[0].size
    skew = np.max(abs(hessians - hessians.transpose(0, 2, 1)), axis=(1, 2))
    if np.any(skew > 1e-12 * np.max(abs(hessians), axis=(1, 2))):
        raise ValueError("large Hessian asymmetry")
    cov = {key: np.full_like(hessians, np.nan) for key in ("observed", "expected")}
    failures = {}
    max_normalization_gap = 0.0
    for i, (params, score, h) in enumerate(zip(p, scores, hessians, strict=True)):
        fisher = information(params, y.shape[1])
        # Independent residual-curvature correction for log k at the MLE.
        k, gain, sigma = params
        m = gain * np.exp(-TIMES * k)
        analytic = fisher.copy()
        analytic[0, 0] -= np.sum((y[i] - m) * m * (k * TIMES) ** 2) / sigma**2
        np.testing.assert_allclose(h, analytic, rtol=1e-10, atol=1e-8)
        for method, matrix in [("observed", h), ("expected", fisher)]:
            try:
                u = physical_uncertainty(
                    matrix / n,
                    np.diag(params),
                    method=method,
                    score=score / n,
                    count=n,
                    rcond=RCOND,
                )
                summed = physical_uncertainty(
                    matrix, np.diag(params), method=method, score=score, rcond=RCOND
                )
                if not u.stable.all() or not summed.stable.all():
                    raise ValueError("unstable rank")
                # Mean and summed scores must agree even near zero cross derivatives.
                gap = np.max(abs(summed.covariance - u.covariance))
                max_normalization_gap = max(max_normalization_gap, float(gap))
                np.testing.assert_allclose(summed.covariance, u.covariance, rtol=1e-7, atol=1e-11)
                # Independent transformation by a direct solve, including cross terms.
                direct = np.diag(params) @ np.linalg.solve(matrix, np.diag(params))
                np.testing.assert_allclose(u.covariance, direct, rtol=1e-7, atol=1e-11)
                cov[method][i] = u.covariance
            except ValueError as error:
                label = f"{method} {error}"
                failures.setdefault(label, dict(count=0, first_interior_index=i))["count"] += 1
    return cov, dict(
        failures=failures,
        max_abs_score=float(abs(scores).max()),
        max_abs_covariance_gap_sum_vs_mean=max_normalization_gap,
        max_hessian_skew=float(skew.max()),
    )


def wilson(hits, n):
    fraction = hits / n
    center = (hits + Z**2 / 2) / (n + Z**2)
    radius = Z * np.sqrt(n * fraction * (1 - fraction) + Z**2 / 4) / (n + Z**2)
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(interval, truth, attempted):
    lo, hi = interval
    valid = np.isfinite(lo) & ~np.isnan(hi) & (hi >= lo)
    n = int(valid.sum())
    hits = int((valid & (lo <= truth) & (truth <= hi)).sum())
    result = dict(
        hits=hits,
        available=n,
        unavailable=attempted - n,
        hits_per_attempt=hits / attempted,
        hits_per_attempt_wilson95=wilson(hits, attempted),
        nonpositive_lower=int((lo <= 0).sum()),
        unbounded_upper=int(np.isposinf(hi).sum()),
    )
    if n:
        width = float(np.median(hi[valid] - lo[valid]))
        result.update(
            conditional_coverage=hits / n,
            conditional_wilson95=wilson(hits, n),
            median_width=width if np.isfinite(width) else None,
        )
    return result


def experiment(seed, truth, reps, trials, draws):
    sample, resample = map(np.random.default_rng, seed.spawn(2))
    k, gain, sigma = truth
    y = gain * np.exp(-k * TIMES) + sigma * sample.normal(size=(trials, reps, 3))
    p, bad = fit(y)
    boundary = ~bad & (p[:, 0] == 0)
    keep = ~(bad | boundary)
    failed = np.flatnonzero(~keep)
    sd_with_boundary = p[~bad].std(axis=0, ddof=1)
    p, y = p[keep], y[keep]
    if len(p) < 2:
        raise ValueError("too few interior fits")
    # Check the exact root against both limits and the true parameter.
    at_truth = conditional(y, np.full(len(p), np.exp(-k)))[1]
    for variance in (
        conditional(y, np.zeros(len(p)))[1],
        conditional(y, np.ones(len(p)))[1],
        at_truth,
    ):
        np.testing.assert_array_less(p[:, 2] ** 2, variance + 1e-13)
    cov, diagnostics = local(y, p)
    intervals = {"profile": profile(y, p)}
    # Independent membership test from the LR statistic evaluated at truth.
    lower, upper = intervals["profile"]
    lr = y[0].size * np.log(at_truth / p[:, 2] ** 2)
    np.testing.assert_array_equal((lower <= k) & (k <= upper), lr <= Z**2)
    intervals["bootstrap"], spread, boot = bootstrap(resample, p, reps, draws)
    mean_cov = {}
    for key, matrices in cov.items():
        valid = np.isfinite(matrices).all(axis=(1, 2))
        mean_cov[key] = matrices[valid].mean(axis=0).tolist() if valid.any() else None
        se = np.sqrt(matrices[:, 0, 0])
        intervals[key] = p[:, 0] + np.array([[-Z], [Z]]) * se
    return dict(
        truth=truth,
        replicates_per_time=reps,
        attempted=trials,
        interior=len(p),
        unsupported=int(bad.sum()),
        boundary=int(boundary.sum()),
        first_excluded_index=int(failed[0]) if failed.size else None,
        sd_including_boundary=sd_with_boundary.tolist(),
        empirical_mean=p.mean(axis=0).tolist(),
        empirical_sd=p.std(axis=0, ddof=1).tolist(),
        empirical_covariance=np.cov(p.T).tolist(),
        mean_covariance=mean_cov,
        rms_bootstrap_rate_sd=float(np.sqrt(np.nanmean(spread**2)))
        if np.isfinite(spread).any()
        else None,
        bootstrap_refits=boot,
        diagnostics=diagnostics,
        intervals={key: summarize(bounds, k, trials) for key, bounds in intervals.items()},
    )


def single_time():
    """At 1 s only the product gain exp(−k) and noise can be estimated."""
    k, gain, sigma = 0.5, 1.2, 0.1
    m = gain * np.exp(-k)
    row = np.array([-k * m, m, 0.0])
    targets = np.vstack([np.diag([k, gain, sigma]), row])
    # Balanced readings at m +/- sigma make this a stationary fit.
    w = np.vstack([row / sigma, row / sigma, [0, 0, 2]])
    u = physical_uncertainty(w.T @ w, targets, method="expected", score=np.zeros(3), rcond=RCOND)
    assert u.rank == 2 and u.stable.tolist() == [False, False, True, True]
    assert np.all(np.isinf(np.diag(u.covariance)[:2]))
    np.testing.assert_allclose(u.covariance[3, 3], sigma**2 / 2)
    return dict(rank=u.rank, stable_rate_gain_noise_signal=u.stable.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=399)
    args = parser.parse_args()
    if args.trials < 10 or args.draws < 40:
        parser.error("require at least 10 trials and 40 bootstrap draws")
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        parser.error("set JAX_ENABLE_X64=1 and JAX_PLATFORMS=cpu")
    regular, weak, dense = np.random.SeedSequence(args.seed).spawn(3)
    result = dict(
        **vars(args),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        jax=jax.__version__,
        device="cpu",
        precision="float64",
        rcond=RCOND,
        order=["k_per_second", "gain", "noise_sd"],
        times_s=TIMES.tolist(),
        nominal=0.95,
        single_time=single_time(),
        conditioning="Only interior fits enter empirical moments and intervals unless labeled. "
        "Hits per attempt count an unavailable interval as no hit.",
        expected="Mean-response Gauss-Newton plus expected log-noise curvature 2n.",
        bootstrap="Parametric percentile, including zero-rate draws.",
        regular=experiment(regular, [0.55, 1.2, 0.12], 10, args.trials, args.draws),
        dense=experiment(dense, [0.55, 1.2, 0.12], 100, args.trials, args.draws),
        weak=experiment(weak, [0.09, 1.2, 0.2], 3, args.trials, args.draws),
    )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
