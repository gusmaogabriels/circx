"""Fixed species-PSSH and partial-equilibrium partitions for the coupled DAE solver."""
from dataclasses import dataclass
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np

from .._api import DAEProblem, ODEProblem


@dataclass(frozen=True)
class ChemicalPartition:
    """A solver-ready problem and its change of coordinates back to species."""

    problem: DAEProblem | ODEProblem
    species_basis: object

    def species_states(self, states):
        """Recover species in their input order from one solver state or a history."""
        return jnp.asarray(states) @ self.species_basis.T

    def species_velocity(self, t, state, parameters):
        """Species velocity on a consistent, regular branch at fixed parameters.

        For a DAE this differentiates the constraints in time, including the
        explicit time dependence of rates and flow. Supply one solver state
        (differential then algebraic coordinates). Inputs must already satisfy
        the same initialization and regularity conditions as simulate().
        """
        return self.species_states(_state_velocity(self.problem, t, state, parameters))


def _state_velocity(problem, t, state, parameters):
    """Derivative in the supplied ODE or semi-explicit DAE coordinates."""
    state = jnp.asarray(state)
    if isinstance(problem, ODEProblem):
        if state.shape != jnp.asarray(problem.initial).shape:
            raise ValueError("Supply one complete solver state")
        return problem.rhs(t, state, parameters)
    nx = jnp.asarray(problem.initial_x).size
    if state.shape != (nx + jnp.asarray(problem.initial_z).size,):
        raise ValueError("Supply one complete solver state")
    x, z = state[:nx], state[nx:]
    t = jnp.asarray(t, dtype=state.dtype)
    dx = problem.rhs(t, x, z, parameters)
    def residual(time, differential, algebraic):
        return problem.constraint(time, differential, algebraic, parameters)
    _, forcing = jax.jvp(lambda time, v: residual(time, v, z),
                         (t, x), (jnp.ones_like(t), dx))
    gz = jax.jacfwd(residual, argnums=2)(t, x, z)
    dz = jnp.linalg.solve(gz, -forcing)
    return jnp.concatenate((dx, dz))


def _indices(values, size, label):
    values = tuple(values)
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral)
           or not 0 <= i < size for i in values):
        raise ValueError(f"{label} must contain indices in [0, {size})")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} contains duplicate indices")
    return np.array(values, dtype=int)


def _partition_operators(matrix, pssh, equilibrium):
    """Eliminate equilibrium fluxes from D y' = b + M_eq lambda."""
    n = len(matrix)
    storage = np.ones(n)
    storage[pssh] = 0
    if not equilibrium.size:
        differential = np.eye(n)[storage.astype(bool)]
        balances = np.eye(n)[pssh]
        return np.vstack((differential, balances)).T, differential, balances

    columns = matrix[:, equilibrium]
    scales = np.max(np.abs(columns), axis=0)
    if np.any(scales == 0):
        raise ValueError("An equilibrium reaction has no state-space direction")
    directions = columns / scales
    left, sigma, _ = np.linalg.svd(directions, full_matrices=True)
    tol = np.finfo(float).eps * max(directions.shape)
    if len(sigma) < len(equilibrium) or sigma[-1] <= tol * sigma[0]:
        raise ValueError("Equilibrium reactions must have independent columns")
    invariants = left[:, len(equilibrium):].T
    # The equilibrium flux drops out of L D y' = L b. The nonzero singular
    # rows give differential coordinates. The other rows require zero source.
    left, sigma, right = np.linalg.svd(invariants * storage, full_matrices=True)
    rank = np.count_nonzero(sigma > np.finfo(float).eps * n)
    slow_rhs = (left[:, :rank].T @ invariants) / sigma[:rank, None]
    balances = left[:, rank:].T @ invariants
    return right.T, slow_rhs, balances


def chemical_dae(stoichiometry, directional_rates, initial, *, pssh_species=(),
                 equilibrium_reactions=(), transport=None, admissible=None):
    """Build a declared partition of a finite-rate species balance.

    The static matrix has species rows and one forward stoichiometric column
    per reaction, in the coordinates of `initial`. Include any constant unit
    conversions in that matrix. `directional_rates(t, y, p)` returns forward
    and reverse rate vectors in column order. Use zero reverse rates for
    irreversible reactions and select only reversible columns for equilibrium.
    Optional callbacks `transport(t, y, p)` and `admissible(t, y, p)` also
    use the original species order. Supply independent state coordinates and
    a consistent initial state on a locally regular constraint branch.

    PSSH neglects accumulation in the selected species rows. Partial
    equilibrium imposes equality of directional rates and retains the slow
    inventory balances that eliminate the unknown exchange flux. Both choices
    may be used together, including when an equilibrium reaction involves a
    PSSH species. Empty selections return the full ODE.
    """
    matrix = np.asarray(stoichiometry, dtype=float)
    initial = jnp.asarray(initial)
    if (matrix.ndim != 2 or min(matrix.shape) == 0 or not np.isfinite(matrix).all()
            or initial.shape != (matrix.shape[0],)):
        raise ValueError("Supply a finite species-by-reaction matrix and matching initial vector")
    if initial.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("Initial species coordinates must be floating point")
    if not callable(directional_rates) or any(
            f is not None and not callable(f) for f in (transport, admissible)):
        raise TypeError("Rates, transport and admissibility must be callbacks")
    n, m = matrix.shape
    pssh = _indices(pssh_species, n, "pssh_species")
    eq = _indices(equilibrium_reactions, m, "equilibrium_reactions")
    basis, slow, balances = _partition_operators(matrix, pssh, eq)
    nx = len(slow)
    if not nx:
        raise ValueError("The coupled time integrator requires a differential coordinate")
    other = np.setdiff1d(np.arange(m), eq)
    basis, slow, balances, source = [
        jnp.asarray(a, dtype=initial.dtype) for a in (basis, slow, balances, matrix[:, other])]

    def net_rates(t, y, p):
        forward, reverse = directional_rates(t, y, p)
        forward, reverse = jnp.asarray(forward), jnp.asarray(reverse)
        if forward.shape != (m,) or reverse.shape != (m,):
            raise ValueError("Each directional rate vector must match the reaction columns")
        return forward - reverse

    def finite_source(t, y, p, rates):
        value = source @ rates[other]
        if transport is None:
            return value
        flow = jnp.asarray(transport(t, y, p))
        if flow.shape != (n,):
            raise ValueError("Transport must return one source per species coordinate")
        return flow + value

    if nx == n:
        def full_rhs(t, y, p):
            return finite_source(t, y, p, net_rates(t, y, p))
        options = {} if admissible is None else {"admissible": admissible}
        return ChemicalPartition(ODEProblem(full_rhs, initial, **options), basis)

    def species(x, z):
        return basis @ jnp.concatenate((x, z))

    def rhs(t, x, z, p):
        y = species(x, z)
        return slow @ finite_source(t, y, p, net_rates(t, y, p))

    def constraint(t, x, z, p):
        y = species(x, z)
        rates = net_rates(t, y, p)
        if not len(balances):
            return rates[eq]
        return jnp.concatenate((balances @ finite_source(t, y, p, rates), rates[eq]))

    coordinates = basis.T @ initial
    options = {} if admissible is None else {
        "admissible": lambda t, x, z, p: admissible(t, species(x, z), p)}
    problem = DAEProblem(rhs, constraint, coordinates[:nx], coordinates[nx:], **options)
    return ChemicalPartition(problem, basis)
