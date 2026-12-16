"""Choose a fixed chemical partition by screening and finite-rate replay."""

from dataclasses import dataclass
import jax
import numpy as np
from .._api import simulate
from ..core.integration.refinement import coordinates, scaled_change
from .chemical_dae import ChemicalPartition, chemical_dae
from .partition_screen import make_partition_screen


@dataclass(frozen=True)
class PartitionTrial:
    pssh_species: tuple
    equilibrium_reactions: tuple
    reason: str
    error: float
    first_failure: int | None = None


@dataclass(frozen=True)
class PartitionSelection:
    partition: ChemicalPartition
    selected: PartitionTrial | None
    trials: tuple[PartitionTrial, ...]


def select_partition(
    stoichiometry,
    directional_rates,
    initial,
    parameters,
    *,
    grid,
    horizon,
    atol,
    screen,
    candidates=None,
    observe=None,
    rtol=0.0,
    transport=None,
    admissible=None,
    method=None,
):
    """Select at fixed parameters on a previously resolved grid.

    By default try every single species QSS and single reaction QE in turn.
    To test combinations supply pairs of (species indices, reaction indices).
    Screen thresholds have the units and meanings of make_partition_screen.
    Compare common observable arrays from observe(times, species, parameters).
    Return the full system if no reduced partition qualifies.
    """
    times = coordinates(grid)
    if not np.isscalar(horizon) or not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be positive and finite")
    opts = dict(transport=transport, admissible=admissible)
    full = chemical_dae(stoichiometry, directional_rates, initial, **opts)
    baseline = simulate(full.problem, parameters, grid=times, method=method)
    if not bool(baseline.success):
        raise ValueError("finite-rate reference failed")

    def observation(part, run):
        y = part.species_states(run.states)
        return y if observe is None else observe(run.ts, y, parameters)

    reference = observation(full, baseline)
    if not np.isfinite(scaled_change(reference, reference, atol, rtol)):
        raise ValueError("nonfinite reference observable")
    n, m = np.shape(stoichiometry)
    if candidates is None:
        # A single algebraic constraint needs a differential coordinate
        # left over. A zero column has no equilibrium direction.
        candidates = [
            ((), (j,)) for j in range(m) if n > 1 and np.any(np.asarray(stoichiometry)[:, j])
        ]
        if n > 1:
            candidates.extend(((i,), ()) for i in range(n))
    trials = []
    best = None
    chosen = full
    for species, reactions in candidates:
        species, reactions = tuple(species), tuple(reactions)
        part, assess = make_partition_screen(
            stoichiometry,
            directional_rates,
            initial,
            pssh_species=species,
            equilibrium_reactions=reactions,
            **opts,
            **screen,
        )
        passed = jax.vmap(lambda t, y: assess(t, y, parameters, horizon).passed)(
            baseline.ts, full.species_states(baseline.states)
        )
        failed = np.flatnonzero(~np.asarray(passed))
        if failed.size:
            trials.append(PartitionTrial(species, reactions, "screen", np.inf, int(failed[0])))
            continue
        reduced = simulate(part.problem, parameters, grid=baseline.ts, method=method)
        if not bool(reduced.success):
            first = (
                0
                if not np.isfinite(reduced.states[0]).all()
                else int(np.flatnonzero(~np.asarray(reduced.step_success))[0] + 1)
            )
            trials.append(PartitionTrial(species, reactions, "solve", np.inf, first))
            continue
        change = scaled_change(reference, observation(part, reduced), atol, rtol)
        trial = PartitionTrial(species, reactions, "accepted" if change <= 1 else "replay", change)
        trials.append(trial)
        rank = (-(len(species) + len(reactions)), change)
        if change <= 1 and (best is None or rank < best[0]):
            best = (rank, trial)
            chosen = part
    return PartitionSelection(chosen, None if best is None else best[1], tuple(trials))
