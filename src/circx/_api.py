"""Python problem interface for fixed-grid differential and algebraic systems."""
from dataclasses import dataclass
from functools import partial
from numbers import Integral
from typing import Callable
import jax
import jax.numpy as jnp
from .core.integration.finite_rate import FiniteRateResult, finite_rate_integrate


def _finite_state(t, state, parameters):
    del t, parameters
    return jnp.all(jnp.isfinite(state))


@partial(jax.tree_util.register_dataclass,
         data_fields=["initial"], meta_fields=["rhs", "admissible"])
@dataclass(frozen=True)
class ODEProblem:
    """Flat real state, pure JAX vector field and optional domain predicate.

    The initial state is a live PyTree leaf. Callbacks are static metadata.
    Negative states are allowed by default. Parameters are passed to simulate.
    """
    rhs: Callable
    initial: object
    admissible: Callable = _finite_state

    def __post_init__(self):
        if not callable(self.rhs) or not callable(self.admissible):
            raise TypeError("rhs and admissible must be callable")


def _finite_pair(t, x, z, parameters):
    return jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(z))


@partial(jax.tree_util.register_dataclass,
         data_fields=["initial_x", "initial_z"], meta_fields=["rhs", "constraint", "admissible"])
@dataclass(frozen=True)
class DAEProblem:
    """Regular semi-explicit index-one system x' = rhs(t,x,z,p), 0 = constraint(t,x,z,p).

    initial_x and initial_z are nonempty flat vectors with the same floating
    dtype. Supply consistent initial values on the selected branch. The two
    callbacks return vectors shaped like x and z, respectively. The optional
    admissible(t,x,z,p) returns one Boolean. Result states concatenate x and z.
    """
    rhs: Callable
    constraint: Callable
    initial_x: object
    initial_z: object
    admissible: Callable = _finite_pair

    def __post_init__(self):
        if not all(callable(callback) for callback in (self.rhs, self.constraint, self.admissible)):
            raise TypeError("rhs, constraint and admissible must be callable")


@dataclass(frozen=True)
class BackwardEuler:
    """Fixed-grid method. Root tolerances are not time-error tolerances."""
    newton_iters: int = 12
    root_atol: object = 1e-10
    root_rtol: object = 1e-8
    constraint_atol: object = 1e-10

    def __post_init__(self):
        if isinstance(self.newton_iters, bool) or not isinstance(self.newton_iters, Integral):
            raise TypeError("newton_iters must be a static integer")
        if self.newton_iters < 0:
            raise ValueError("newton_iters must be nonnegative")


def simulate(problem: ODEProblem | DAEProblem, parameters, *, grid,
             method: BackwardEuler | None = None) -> FiniteRateResult:
    """Return full states, times and per-step diagnostics as a JAX PyTree.

    Each adjacent grid pair is one step. Failed endpoints and unattempted
    suffixes remain NaN. Inspect success before using states. JIT, JVP and VJP
    apply to accepted regular roots. Differentiate .states, not the Boolean
    diagnostics. DAE states concatenate differential then algebraic coordinates.
    """
    if not isinstance(problem, (ODEProblem, DAEProblem)):
        raise TypeError("simulate requires an ODEProblem or DAEProblem")
    method = BackwardEuler() if method is None else method
    if not isinstance(method, BackwardEuler):
        raise TypeError("only BackwardEuler is registered for this interface")
    options = dict(newton_iters=method.newton_iters, root_atol=method.root_atol,
                   root_rtol=method.root_rtol)
    if isinstance(problem, DAEProblem):
        return finite_rate_integrate(
            problem.rhs, problem.admissible, grid, problem.initial_x, parameters,
            constraint=problem.constraint, algebraic_initial=problem.initial_z,
            constraint_atol=method.constraint_atol, **options)
    return finite_rate_integrate(
        problem.rhs, problem.admissible, grid, problem.initial, parameters, **options)
