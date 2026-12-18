"""Exact species sums for closed first-order reaction networks."""

from dataclasses import dataclass
from numbers import Integral

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class UnimolecularLumping:
    """A fixed partition. Only the states and rate coefficients are dynamic."""

    groups: tuple
    inactive_rates: tuple
    rate_count: int
    _membership: tuple
    _edges: tuple
    _channels: tuple

    def aggregate(self, y):
        """Sum the last axis of a full state or history in group order."""
        y = jnp.asarray(y)
        if not y.ndim or y.shape[-1] != len(self._membership):
            raise ValueError("expected one state per original species")
        z = jnp.zeros((*y.shape[:-1], len(self.groups)), y.dtype)
        return z.at[..., jnp.asarray(self._membership)].add(y)

    def observe(self, z):
        """Apply the protected linear measurement map to reduced states."""
        z = jnp.asarray(z)
        if not z.ndim or z.shape[-1] != len(self.groups):
            raise ValueError("expected one state per group")
        return z @ jnp.asarray(self._channels).T

    def rhs(self, t, z, k):
        """Reduced field for ODEProblem. Supply rates in original slot order."""
        del t
        z, k = jnp.asarray(z), jnp.asarray(k)
        if z.shape != (len(self.groups),) or k.shape != (self.rate_count,):
            raise ValueError("expected one state per group and one coefficient per rate slot")
        if z.dtype != k.dtype or not jnp.issubdtype(z.dtype, jnp.floating):
            raise TypeError("states and rates must share a floating dtype")
        dz = jnp.zeros_like(z)
        if self._edges:
            src, dst, slot = jnp.asarray(self._edges).T
            flux = z[src] * k[slot]
            dz = dz.at[src].add(-flux).at[dst].add(flux)
        valid = jnp.all(jnp.isfinite(k) & (k >= 0)) & jnp.all(jnp.isfinite(z))
        return jnp.where(valid, dz, jnp.nan)


def _index(i):
    if not isinstance(i, Integral) or isinstance(i, bool) or i < 0:
        raise ValueError("species and rate indices must be nonnegative integers")
    return int(i)


def _split(groups, signatures):
    """Split each old block independently, preserving first-appearance order."""
    result = []
    for group in groups:
        blocks = {}
        for i in group:
            blocks.setdefault(signatures[i], []).append(i)
        result.extend(tuple(block) for block in blocks.values())
    return tuple(result)


def lump_unimolecular(edges, observation, *, groups=None):
    """Construct or verify exact sums for closed first-order conversions.

    Each edge (i, j, r) contributes k[r] * y[i] to the flux from i to j.
    Repeat a rate index only for coefficients tied over the entire fit.
    Observation rows are fixed linear channels, one column per species.
    Supply explicit groups as a partition of the zero-based species indices
    or omit them for automatic refinement. Construct outside JIT.
    """
    # Preserve integer distinctions before any float conversion. A rounded
    # detector column could otherwise hide a species during refinement.
    channels = np.asarray(observation, dtype=object)
    if (
        channels.ndim != 2
        or not channels.size
        or any(
            not isinstance(c, (int, float, np.integer, np.floating))
            or isinstance(c, bool)
            or (isinstance(c, Integral) and abs(int(c)) > 2**53)
            or not np.isfinite(c)
            or c != float(c)
            for c in channels.flat
        )
    ):
        raise ValueError("expected a finite channel-by-species matrix representable in float64")
    n = channels.shape[1]
    edges = tuple(tuple(map(_index, edge)) for edge in edges)
    if not edges or any(len(edge) != 3 for edge in edges):
        raise ValueError("supply nonempty (source, destination, rate) triples")
    if any(max(i, j) >= n or i == j for i, j, _ in edges):
        raise ValueError("each edge must connect distinct species in the observation matrix")
    slots = {r for _, _, r in edges}
    if max(slots) != len(slots) - 1:
        raise ValueError("rate indices must be contiguous from zero")

    automatic = groups is None
    if automatic:
        groups = (tuple(range(n)),)
    else:
        groups = tuple(tuple(map(_index, g)) for g in groups)
        if not all(groups) or sorted(i for g in groups for i in g) != list(range(n)):
            raise ValueError("groups must partition all species exactly once")

    visible = _split(groups, tuple(map(tuple, channels.T)))
    if not automatic and visible != groups:
        raise ValueError("an observation distinguishes species inside a group")
    groups = visible
    while True:
        owner = [0] * n
        for block, members in enumerate(groups):
            for i in members:
                owner[i] = block
        # Compare multisets, not fitted rate values. Internal transfers cancel.
        outgoing = [[] for _ in range(n)]
        for i, j, r in edges:
            if owner[i] != owner[j]:
                outgoing[i].append((owner[j], r))
        signatures = [tuple(sorted(row)) for row in outgoing]
        refined = _split(groups, signatures)
        if refined == groups:
            break
        if not automatic:
            raise ValueError("group outflows differ for at least one rate slot or destination")
        groups = refined

    # One representative per source block multiplies the entire block sum.
    reduced = tuple((b, j, r) for b, g in enumerate(groups) for j, r in signatures[g[0]])
    hidden = tuple(sorted(slots - {r for _, _, r in reduced}))
    detector = tuple(tuple(float(row[g[0]]) for g in groups) for row in channels)
    return UnimolecularLumping(groups, hidden, len(slots), tuple(owner), reduced, detector)
