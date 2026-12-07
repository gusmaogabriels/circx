"""Numerical acceptance contract for the fixed-PSSH PFR solver.

These checks certify finite, feasible reconstructions at evaluated stages.
They do not bound trajectory error or establish an invariant slow manifold.
"""
from enum import IntEnum

import jax.numpy as jnp
import numpy as np


class SolveStatus(IntEnum):
    SUCCESS = 0
    MAX_STEPS = 1
    NONFINITE = 2
    PSSH_NOT_CONVERGED = 3
    CONSTRAINT_VIOLATION = 4
    ERROR_TEST_FAILED = 5
    STEP_UNDERFLOW = 6
    INVALID_INPUT = 7


# A numeric status keeps the complete result compatible with jax.jit.
RUNNING = -1
CHECK_NAMES = (
    'surface_relative_residual', 'surface_rate_residual',
    'site_balance_error', 'negative_state', 'flow_closure_error',
    'gas_conservation_error', 'gas_reconstruction_error', 'nonfinite',
)


def gas_conservation_rows(mkm):
    """Independent gas invariants implied by M_g r and M_s r = 0.

    For any [c_g, c_s] M = 0, c_g dF/dW = -c_s M_s r = 0.
    Compute this static structural basis once at trace time. Pure site
    invariants have no gas component and must not amplify SVD roundoff.
    Each returned row has unit L1 norm; errors use inlet total-flow units.
    """
    return jnp.asarray(_gas_conservation_rows(mkm))


def _gas_conservation_rows(mkm):
    M = np.asarray(mkm.M, dtype=float)
    u, singular, _ = np.linalg.svd(M, full_matrices=True)
    tol = max(M.shape) * np.finfo(float).eps * singular[0]
    rank = np.count_nonzero(singular > tol)
    gas = u[:mkm.nobs, rank:].T
    if not gas.size:
        return np.zeros((0, mkm.nobs))
    _, sg, vh = np.linalg.svd(gas, full_matrices=False)
    rows = vh[sg > 1e-12]
    return rows / np.abs(rows).sum(axis=1, keepdims=True)


def make_steady_gas_source(mkm):
    """Fit the gas source in its PSSH conservation space.

    Gross directional flux is a proxy for cancellation in each gas row.
    The fit favors rows with smaller gross flux and caps the weight ratio
    to keep the least-squares solve numerically full rank.
    """
    gas_stoich = mkm.M[:mkm.nobs]
    constraints = _gas_conservation_rows(mkm)
    if constraints.shape[0] == 0:
        return lambda rates: gas_stoich @ rates
    _, _, vh = np.linalg.svd(constraints, full_matrices=True)
    basis = jnp.asarray(vh[constraints.shape[0]:].T)
    if basis.shape[1] == 0:
        return lambda rates: jnp.zeros(mkm.nobs, dtype=rates.dtype)

    def source(rates):
        raw = gas_stoich @ rates
        gross = jnp.abs(gas_stoich) @ jnp.abs(rates)
        peak = jnp.max(gross)
        relative = gross / jnp.where(peak > 0., peak, 1.)
        floor = jnp.sqrt(jnp.finfo(rates.dtype).eps)
        scale = jnp.maximum(relative, floor)
        weights = jnp.min(scale) / scale
        q, r = jnp.linalg.qr(weights[:, None] * basis, mode='reduced')
        return basis @ jnp.linalg.solve(r, q.T @ (weights * raw))

    return source


def state_checks(mkm, y, logk, temperature, gas_rows, inlet_gas):
    """Check one nondimensional reconstructed state with the actual rate law.

    Surface residual is scaled separately by each species' gross production
    plus consumption. A zero-activity row has zero relative residual. This
    prevents a fast unrelated reaction from hiding a weak unresolved balance.
    Absolute surface rates are also retained, before any common rate scaling.
    """
    ng = mkm.nobs
    gas, theta = y[:ng], y[ng:-1]
    total = jnp.sum(gas)
    x = jnp.concatenate((gas / jnp.where(total > 0, total, 1.), theta))
    rates = mkm.r([logk], [x, temperature])
    Ms = mkm.M[ng:]
    residual = Ms @ rates
    gross = jnp.abs(Ms) @ jnp.abs(rates)
    relative = jnp.abs(residual) / jnp.where(gross > 0, gross, 1.)
    finite = (jnp.all(jnp.isfinite(y)) & jnp.all(jnp.isfinite(rates))
              & jnp.all(jnp.isfinite(residual)) & jnp.all(jnp.isfinite(gross)))
    metrics = jnp.stack((
        jnp.max(relative), jnp.max(jnp.abs(residual)),
        jnp.max(jnp.abs(mkm.pool_indicator @ theta - mkm.site_capacity)),
        jnp.maximum(0., -jnp.min(y)), jnp.abs(y[-1] - total),
        jnp.max(jnp.abs(gas_rows @ (gas - inlet_gas)), initial=0.),
        jnp.array(0., dtype=y.dtype),  # Filled by the step that reconstructs gas.
        (~finite | (total <= 0)).astype(y.dtype),
    ))
    # Never let a NaN comparison pass an acceptance predicate.
    return jnp.nan_to_num(metrics, nan=jnp.inf, posinf=jnp.inf, neginf=jnp.inf)


def check_status(metrics, pssh_tol, constraint_tol):
    """First failing class; absolute rate residual is diagnostic, not a gate."""
    constraints_bad = jnp.any(metrics[2:7] > constraint_tol)
    return jnp.where(
        metrics[7] > 0, int(SolveStatus.NONFINITE),
        jnp.where(metrics[0] > pssh_tol, int(SolveStatus.PSSH_NOT_CONVERGED),
                  jnp.where(constraints_bad, int(SolveStatus.CONSTRAINT_VIOLATION),
                            RUNNING))).astype(jnp.int32)
