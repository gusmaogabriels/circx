"""Nominate algebraic constraints from full finite-rate trajectories."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..._api import ODEProblem, simulate
from ...measurements import _positive
from ..chemical_dae import chemical_dae
from ..routes import RouteMassAction


@dataclass(frozen=True)
class Nomination:
    """Worst sampled diagnostics across reference fits, perturbations and grids."""

    candidate: tuple
    peak: float
    integrated: float | None
    relaxation_count: float
    startup_peak: float
    speed_readings: float | None
    speed_validation: float | None
    failures: tuple


def _metrics(t, imbalance, gross, decay, fraction):
    """Check the undivided inequality first, including zero-flow nodes."""
    if not all(np.isfinite(x).all() for x in (imbalance, gross, decay)) or np.any(gross < 0):
        raise ValueError("invalid finite-rate diagnostic")
    weights = np.diff(t) / 2
    weights = np.r_[weights, 0.0] + np.r_[0.0, weights]
    d = np.abs(imbalance)
    ratios = np.divide(d, gross, out=np.zeros_like(d), where=gross > 0)
    ratios[(gross == 0) & (d > 0)] = np.inf
    active = weights @ gross.reshape(len(t), -1)
    total = weights @ d.reshape(len(t), -1)
    if not np.isfinite(active).all() or not np.isfinite(total).all():
        raise ValueError("nonfinite integrated activity")
    integrated = np.divide(total, active, out=np.zeros_like(total), where=active > 0)
    # Integrate each cell separately. An inactive or unbalanced interior
    # cell must veto the shared constraint, even with a clean outlet.
    axes = tuple(range(d.ndim - 1))
    by_cell = (-1, d.shape[-1])
    return (
        ratios.max(axes),
        integrated.reshape(by_cell).max(0),
        decay.min(axes),
        (active > 0).reshape(by_cell).all(0),
        np.all(d <= fraction * gross, axis=axes),
    )


@dataclass(frozen=True)
class KineticDiscovery:
    """Finite model and observation operator for automatic fit_partitions.

    times(grid) supplies physical time nodes. observe(grid, times, species_states,
    parameters, pssh_indices, qe_indices) returns PartitionPrediction. The horizon
    is the shortest physical timescale to protect in the same time units.
    """

    stoichiometry: object
    directional_rates: object
    initial: object
    times: object
    method: object
    observe: object
    horizon: float
    balance_fraction: float
    min_relaxations: float
    transport: object = None
    admissible: object = None

    def __post_init__(self):
        _positive(self.horizon, "horizon")
        _positive(self.min_relaxations, "min_relaxations")
        self._check_initial()
        if _positive(self.balance_fraction, "balance_fraction") >= 1:
            raise ValueError("balance_fraction must be below one")

    def _check_initial(self):
        if np.asarray(self.initial).dtype != np.float64:
            raise ValueError("automatic discovery requires float64 initial states")

    def _times(self, grid):
        t = np.asarray(self.times(grid), dtype=float)
        if t.shape != (grid[1] + 1,) or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
            raise ValueError("expected strictly increasing finite step times")
        return jnp.asarray(t)

    def _partition(self, s, r):
        return chemical_dae(
            self.stoichiometry,
            self.directional_rates,
            self.initial,
            pssh_species=s,
            equilibrium_reactions=r,
            transport=self.transport,
            admissible=self.admissible,
        )

    def __call__(self, grid, species, reactions):
        t = self._times(grid)
        part = self._partition(species, reactions)

        def predict(q):
            run = simulate(part.problem, q, grid=t, method=self.method)
            y = part.species_states(run.states)
            p = self.observe(grid, t, y, q, species, reactions)
            return p._replace(success=p.success & run.success)

        return predict

    def _kernels(self, grid, *, batched=False):
        M = jnp.asarray(self.stoichiometry, dtype=float)
        n = M.shape[0]
        part = self._partition((), ())
        times = self._times(grid)

        def sources(y, t, q, speed=1.0):
            f, r = map(jnp.asarray, self.directional_rates(t, y, q))
            flow = (
                jnp.zeros_like(y)
                if self.transport is None
                else jnp.asarray(self.transport(t, y, q))
            )
            net = speed * (f - r)
            rhs = M @ net + flow
            gross = jnp.concatenate((abs(M) @ (f + r) + abs(flow), f + r))
            return jnp.concatenate((rhs, net)), (gross, f, r)

        def point(t, y, q):
            d, (gross, f, r) = sources(y, t, q)
            jac = jax.jacfwd(lambda x: sources(x, t, q)[0])(y)
            # PSSH tests one storage row. QE perturbs along its stoichiometric column.
            decay = -jnp.concatenate((jnp.diag(jac[:n]), jnp.sum(jac[n:] * M.T, axis=1)))
            return d, gross, decay, f, r

        @jax.jit
        def trajectory(q, nodes):
            run = simulate(part.problem, q, grid=nodes, method=self.method)
            return run.success, jax.vmap(point, (0, 0, None))(nodes, run.states, q)

        def rhs(t, y, args):
            q, factors = args
            d, _ = sources(y, t, q, factors[n:])
            # Accelerate a pair at fixed K, or shrink one storage coefficient.
            return factors[:n] * d[:n]

        def probe_domain(t, y, args):
            return part.problem.admissible(t, y, args[0])
        problem = ODEProblem(rhs, jnp.asarray(self.initial), admissible=probe_domain)

        @jax.jit
        def probe(q, factors):
            run = simulate(problem, (q, factors), grid=times, method=self.method)
            p = self.observe(grid, times, run.states, q, (), ())
            return run.success & p.success, p.readings, p.validation

        speed = jax.jit(jax.vmap(probe, in_axes=(None, 0))) if batched else probe
        return np.asarray(times), trajectory, speed

    def _nominate(self, kernels, base, offsets, full, limits, *, batched=False):
        """Use full fits only. Proposals still require joint DAE refits."""
        n, m = np.shape(self.stoichiometry)
        keys = [("PSSH", i) for i in range(n)] + [("QE", i) for i in range(m)]
        peak, integrated, startup = np.zeros((3, n + m))
        relax = np.full(n + m, np.inf)
        active = np.ones(n + m, dtype=bool)
        balanced = active.copy()
        startup_ok = active.copy()
        reversible = np.ones(m, dtype=bool)
        probes = []
        for (times, trajectory, probe), fit, model in zip(kernels, base, full, strict=True):
            q = fit.parameters
            probes.append((probe, q, model.evaluate(q)))
            for x in (q, *fit.profile_points, *(q + dx for dx in offsets)):
                ok, (d, g, k, f, r) = jax.device_get(trajectory(x, times))
                if not ok or np.any(f < 0) or np.any(r < 0):
                    raise ValueError("invalid finite trajectory or negative directional flux")
                a, b, c, flowing, passes = _metrics(times, d, g, k, self.balance_fraction)
                # A large first backward Euler step can suppress the very
                # imbalance we seek. Replay a short interval from the same state.
                rate = np.max(np.abs(k))
                dt = times[1] - times[0]
                h = min(dt, 0.05 / rate) if rate > 0 else dt
                first = np.array([times[0], times[0] + h])
                if first[1] <= first[0]:
                    raise ValueError("unresolved startup time")
                good, (ds, gs, ks, fs, rs) = jax.device_get(trajectory(x, first))
                if not good or np.any(fs < 0) or np.any(rs < 0):
                    raise ValueError("invalid finite startup probe")
                sa, _, sc, _, sp = _metrics(first, ds, gs, ks, self.balance_fraction)
                startup = np.maximum(startup, sa)
                c = np.minimum(c, sc)
                peak = np.maximum(peak, a)
                integrated = np.maximum(integrated, b)
                relax = np.minimum(relax, c * self.horizon)
                active &= flowing
                balanced &= passes
                startup_ok &= sp
                both = (f > 0).any(0) & (r > 0).any(0)
                reversible &= both.reshape(-1, m).all(0)

        records = []
        for i, key in enumerate(keys):
            failures = []
            if not active[i]:
                failures.append("inactive")
            if i >= n and not reversible[i - n]:
                failures.append("one-way")
            if not balanced[i]:
                failures.append("peak imbalance")
            if not startup_ok[i]:
                failures.append("startup imbalance")
            if active[i] and integrated[i] > self.balance_fraction:
                failures.append("integrated imbalance")
            if relax[i] < self.min_relaxations:
                failures.append("slow or unstable")
            read = valid = None
            if not failures:
                read = valid = 0.0
                for probe, q, (y, C, _, z, _) in probes:
                    L = np.linalg.cholesky(C)
                    scales = np.ones((2, n + m))
                    scales[:, i] = (2.0, 10.0)
                    if batched:
                        trials = zip(*jax.device_get(probe(q, scales)), strict=True)
                    else:
                        trials = (jax.device_get(probe(q, scale)) for scale in scales)
                    for ok, u, v in trials:
                        if (
                            not ok
                            or u.shape != y.shape
                            or v.shape != z.shape
                            or not np.isfinite(u).all()
                            or not np.isfinite(v).all()
                        ):
                            failures.append("speed solve")
                            break

                        def distance(delta):
                            return float(np.linalg.norm(np.linalg.solve(L, delta.T), axis=0).max())

                        read = max(read, distance(y - u))
                        valid = max(valid, distance(z - v))
                    if failures:
                        break
                if read > limits.readings:
                    failures.append("speed readings")
                if valid > limits.validation:
                    failures.append("speed validation")
            records.append(
                Nomination(
                    key,
                    float(peak[i]),
                    float(integrated[i]) if active[i] else None,
                    float(relax[i]),
                    float(startup[i]),
                    read,
                    valid,
                    tuple(failures),
                )
            )
        return tuple(records)


@dataclass(frozen=True)
class SpatialDiscovery(KineticDiscovery):
    """One common partition across coupled cells with shared stoichiometry.

    initial(grid) returns a float64 (cells, species) array. Rates, transport
    and admissibility see that state shape. Rates return two (cells, reactions)
    arrays. The observation callback sees a leading time axis and local indices.
    The dense coupled solve is intended for small spatial models.
    """

    def _check_initial(self):
        if not callable(self.initial):
            raise ValueError("spatial discovery requires initial(grid)")

    def _coupled(self, grid):
        cells = grid[0]
        matrix = np.asarray(self.stoichiometry, dtype=float)
        if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
            raise ValueError("supply a finite local stoichiometric matrix")
        n, m = matrix.shape
        shape = (cells, n)
        initial = np.asarray(self.initial(grid))
        if initial.shape != shape or initial.dtype != np.float64 or not np.isfinite(initial).all():
            raise ValueError("initial(grid) must return finite float64 (cells, species)")

        def rates(t, y, q):
            f, r = map(jnp.asarray, self.directional_rates(t, y.reshape(shape), q))
            if f.shape != (cells, m) or r.shape != f.shape:
                raise ValueError("expected two (cells, reactions) rate arrays")
            return f.ravel(), r.ravel()

        def flow(t, y, q):
            u = jnp.asarray(self.transport(t, y.reshape(shape), q))
            if u.shape != shape:
                raise ValueError("expected (cells, species) transport sources")
            return u.ravel()

        def domain(t, y, q):
            return self.admissible(t, y.reshape(shape), q)

        def observe(grid, t, y, q, s, r):
            # The first block carries the local indices common to every cell.
            return self.observe(
                grid,
                t,
                y.reshape((len(t), cells, n)),
                q,
                tuple(i for i in s if i < n),
                tuple(j for j in r if j < m),
            )

        coupled = np.kron(np.eye(cells), matrix)
        if isinstance(self.directional_rates, RouteMassAction):
            law = self.directional_rates
            if not np.array_equal(law.matrix, matrix):
                raise ValueError("mass-action and balance stoichiometry must match")
            def coefficients(t, q):
                return tuple(jnp.tile(k, cells) for k in law.coefficients(t, q))
            sites = {}
            if len(law.pools):
                sites = dict(pools=np.kron(np.eye(cells), law.pools),
                             capacities=np.tile(law.capacities, cells))
            rates = RouteMassAction(coupled, coefficients, **sites)

        return KineticDiscovery(
            coupled,
            rates,
            initial.ravel(),
            self.times,
            self.method,
            observe,
            self.horizon,
            self.balance_fraction,
            self.min_relaxations,
            transport=None if self.transport is None else flow,
            admissible=None if self.admissible is None else domain,
        )

    def __call__(self, grid, species, reactions):
        model = self._coupled(grid)
        n, m = np.shape(self.stoichiometry)

        def expand(indices, size):
            indices = tuple(indices)
            if any(type(i) is not int or not 0 <= i < size for i in indices):
                raise ValueError("invalid local partition index")
            return tuple(cell * size + i for cell in range(grid[0]) for i in indices)

        return model(grid, expand(species, n), expand(reactions, m))

    def _kernels(self, grid, *, batched=False):
        times, trajectory, probe = self._coupled(grid)._kernels(grid, batched=batched)
        cells = grid[0]
        n, m = np.shape(self.stoichiometry)

        def local(q, nodes):
            ok, (d, g, k, f, r) = trajectory(q, nodes)

            def unpack(x):
                return x.reshape((len(nodes), cells, -1))

            def fields(x):
                split = cells * n
                return jnp.concatenate((unpack(x[:, :split]), unpack(x[:, split:])), axis=-1)

            return ok, (fields(d), fields(g), fields(k), unpack(f), unpack(r))

        def shared(q, factors):
            # Perturb the same pair or storage coefficient in every cell.
            tiled = [jnp.tile(factors[..., :n], cells), jnp.tile(factors[..., n : n + m], cells)]
            return probe(q, jnp.concatenate(tiled, axis=-1))

        return times, jax.jit(local), jax.jit(shared)
