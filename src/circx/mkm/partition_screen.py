"""Local kinetic and transport tests for a declared chemical DAE partition."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .._api import _finite_nonnegative
from .chemical_dae import _species_domain, chemical_dae


class PartitionAssessment(NamedTuple):
    passed: jax.Array
    transport: jax.Array
    chemistry: jax.Array
    accumulation: jax.Array
    qe_imbalance: jax.Array
    pssh_decay: jax.Array
    qe_decay: jax.Array
    constraint_alignment: jax.Array


def make_partition_screen(stoichiometry, directional_rates, initial, *, pssh_species=(),
                          equilibrium_reactions=(), transport=None, admissible=None,
                          state_scales, max_accumulation_rate, min_chemical_throughput,
                          min_exchange_rate, balance_fraction, min_decay_times,
                          min_constraint_alignment=1e-6):
    """Return a ChemicalPartition and a JIT-compatible assessment at (t, y, p, horizon).

    y is the full finite-rate state in independent physical coordinates. horizon
    is the shortest local time over which the forcing or slow state changes.
    For PSSH, supply scalar or per-selected-species accumulation and throughput
    thresholds in the same units as y/time. For QE the minimum one-way exchange
    is scalar or per-selected-reaction in the original rate units. Fast-block
    decay is a conservative instantaneous contraction test in scaled coordinates.
    A passing sample nominates the declared partition for a full coupled replay.
    """
    pssh_species, equilibrium_reactions = tuple(pssh_species), tuple(equilibrium_reactions)
    if not (pssh_species or equilibrium_reactions):
        raise ValueError("Select at least one species balance or equilibrium reaction")
    partition = chemical_dae(stoichiometry, directional_rates, initial, pssh_species=pssh_species,
                             equilibrium_reactions=equilibrium_reactions, transport=transport,
                             admissible=admissible)
    domain = _species_domain(directional_rates, admissible)
    matrix = np.asarray(stoichiometry, dtype=float)
    scales = np.broadcast_to(np.asarray(state_scales, dtype=float), (matrix.shape[0],))
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("State scales must be positive and finite")
    def thresholds(values, size):
        result = np.broadcast_to(np.asarray(values, dtype=float), (size,))
        if not np.all(np.isfinite(result) & (result > 0)):
            raise ValueError("Activity floors and accumulation allowances must be positive and finite")
        return jnp.asarray(result)
    storage_limit = thresholds(max_accumulation_rate, len(pssh_species))
    activity_floor = thresholds(min_chemical_throughput, len(pssh_species))
    exchange_floor = thresholds(min_exchange_rate, len(equilibrium_reactions))
    if not (0 <= balance_fraction < 1 and np.isfinite(min_decay_times) and min_decay_times > 0
            and 0 < min_constraint_alignment <= 1):
        raise ValueError("Invalid balance, decay or constraint-alignment threshold")

    species = np.asarray(pssh_species, dtype=int)
    eq = np.asarray(equilibrium_reactions, dtype=int)
    nx = partition.problem.initial_x.size
    basis = partition.species_basis
    algebraic, _ = np.linalg.qr(np.asarray(basis[:, nx:]) / scales[:, None])
    fast_q, _ = np.linalg.qr(matrix[:, eq] / scales[:, None])
    matrix, scales, fast_q, algebraic = map(jnp.asarray, (matrix, scales, fast_q, algebraic))

    def decay(block):
        # Euclidean logarithmic norm in dimensionless coordinates, in inverse time.
        return -jnp.linalg.eigvalsh((block + block.T) / 2)[-1]

    def assess(t, y, p, horizon):
        y = jnp.asarray(y)
        def terms(state):
            fwd, rev = (jnp.asarray(v) for v in directional_rates(t, state, p))
            flow = jnp.zeros_like(state) if transport is None else jnp.asarray(transport(t, state, p))
            return fwd, rev, flow
        fwd, rev, flow = terms(y)
        chem = matrix @ (fwd - rev)
        total = flow + chem
        passed = (jnp.isfinite(horizon) & (horizon > 0) & jnp.all(jnp.isfinite(y))
                  & jnp.all(jnp.isfinite(total)) & _finite_nonnegative(fwd)
                  & _finite_nonnegative(rev) & jnp.all(domain(t, y, p)))
        pssh_decay = qe_decay = jnp.array(jnp.inf, dtype=y.dtype)
        if pssh_species:
            def storage(displacement):
                state = y.at[species].add(displacement * scales[species])
                f, r, tr = terms(state)
                return (tr[species] + matrix[species] @ (f-r)) / scales[species]
            pssh_decay = decay(jax.jacfwd(storage)(jnp.zeros_like(y[species])))
            gross = jnp.abs(matrix[species]) @ (fwd + rev)
            allowed = jnp.minimum(storage_limit, balance_fraction * (gross + jnp.abs(flow[species])))
            passed = (passed & jnp.all(gross >= activity_floor)
                      & jnp.all(jnp.abs(total[species]) <= allowed)
                      & (pssh_decay * horizon >= min_decay_times))

        exchange = fwd[eq] + rev[eq]
        imbalance = jnp.abs(fwd[eq] - rev[eq]) / jnp.where(exchange > 0, exchange, 1)
        if equilibrium_reactions:
            def fast_field(displacement):
                state = y + scales * (fast_q @ displacement)
                f, r = directional_rates(t, state, p)
                return fast_q.T @ ((matrix[:, eq] @ (jnp.asarray(f)[eq]-jnp.asarray(r)[eq])) / scales)
            qe_decay = decay(jax.jacfwd(fast_field)(jnp.zeros_like(fwd[eq])))
            passed = (passed & jnp.all(jnp.minimum(fwd[eq], rev[eq]) >= exchange_floor)
                      & jnp.all(imbalance <= balance_fraction)
                      & (qe_decay * horizon >= min_decay_times))

        def constraints(displacement):
            coords = partition._coordinates(y + scales * displacement)
            return partition.problem.constraint(t, coords[:nx], coords[nx:], p)
        rows = jax.jacfwd(constraints)(jnp.zeros_like(y))
        norms = jnp.linalg.norm(rows, axis=1, keepdims=True)
        normalized = rows / jnp.where(norms > 0, norms, 1)
        alignment = jnp.linalg.svd(normalized @ algebraic, compute_uv=False)[-1]
        passed = passed & (alignment >= min_constraint_alignment)
        return PartitionAssessment(passed, flow, chem, total, imbalance, pssh_decay,
                                   qe_decay, alignment)
    return partition, assess
