"""Opt-in grid planning for fixed-grid ODEs and index-one DAEs."""

import jax
import jax.numpy as jnp
import numpy as np
from ._api import ODEProblem, DAEProblem, simulate
from .core.integration.refinement import coordinates, refine_mesh


def simulate_adaptive(
    problem,
    parameters,
    *,
    grid,
    atol,
    rtol=0.0,
    method=None,
    breakpoints=(),
    observe=None,
    tangent=None,
    max_refinements=8,
    consecutive=2,
):
    """Host pilot with nested time grids, optional forcing knots and sensitivity checks.

    observe(times, states, parameters) acts on the union of requested points and
    breakpoints. It must return a real array. With a parameter tangent, stack
    values and directional derivatives on a new leading axis. Supply tolerances
    in those units. Replay the selected grid via simulate for JAX transforms.
    """
    times = coordinates(grid)
    knots = np.asarray(breakpoints)
    if (
        knots.ndim != 1
        or not np.isrealobj(knots)
        or not np.isfinite(knots).all()
        or np.any(knots < times[0])
        or np.any(knots > times[-1])
    ):
        raise ValueError("breakpoints must lie inside the requested time interval")
    anchors = np.union1d(times, knots)

    def solve(nodes):
        result = simulate(problem, parameters, grid=nodes, method=method)
        if not bool(result.success):
            return None
        return result

    def measure(result, idx):
        def projection(r, p):
            vals = r.states[idx]
            return vals if observe is None else observe(r.ts[idx], vals, p)

        if tangent is None:
            return projection(result, parameters)

        def evaluate(p):
            return projection(simulate(problem, p, grid=result.ts, method=method), p)

        return jnp.stack(jax.jvp(evaluate, (parameters,), (tangent,)))

    return refine_mesh(
        solve,
        measure,
        grid=anchors,
        atol=atol,
        rtol=rtol,
        max_refinements=max_refinements,
        consecutive=consecutive,
    )


def mass_matrix_problem(mass, source, initial, *, admissible=None):
    """Wrap a regular mass matrix M(t,x,p) x' = source(t,x,p).

    A singular matrix is a rejected state. For constrained dynamics use DAEProblem.
    """

    def rhs(t, y, p):
        matrix = jnp.asarray(mass(t, y, p))
        if matrix.shape != (y.size, y.size):
            raise ValueError("mass matrix must be square and match the state")
        return jnp.linalg.solve(matrix, source(t, y, p))

    def domain(t, y, p):
        m = jnp.asarray(mass(t, y, p))
        sign, logdet = jnp.linalg.slogdet(m)
        ok = jnp.all(jnp.isfinite(m)) & (sign != 0) & jnp.isfinite(logdet)
        return ok if admissible is None else ok & admissible(t, y, p)

    return ODEProblem(rhs, initial, domain)


def nondimensionalize(problem, *, time_scale, state_scales, constraint_scales=None):
    """Return a problem in t/time_scale and state/state_scales.

    Callbacks and parameters retain physical units. Constraint row scales
    are required for a DAE because row units may differ from state units.
    """

    def scales(value, reference):
        scale = np.broadcast_to(np.asarray(value, float), reference.shape)
        result = jnp.asarray(scale, dtype=reference.dtype)
        if not np.all(np.isfinite(result) & (np.asarray(result) > 0)):
            raise ValueError("scales must be positive, finite and representable")
        return result

    if not isinstance(problem, (ODEProblem, DAEProblem)):
        raise TypeError("expected an ODEProblem or DAEProblem")
    dae = isinstance(problem, DAEProblem)
    x = jnp.asarray(problem.initial_x if dae else problem.initial)
    if x.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("use floating point initial values")
    tau = scales(time_scale, jnp.array(0.0, dtype=x.dtype))
    if not dae:
        if constraint_scales is not None:
            raise ValueError("constraint scales apply only to DAEs")
        s = scales(state_scales, x)
        return ODEProblem(
            lambda t, u, p: tau * problem.rhs(t * tau, u * s, p) / s,
            x / s,
            lambda t, u, p: problem.admissible(t * tau, u * s, p),
        )
    if constraint_scales is None:
        raise ValueError("supply a reference for each algebraic residual")
    z = jnp.asarray(problem.initial_z)
    if z.dtype != x.dtype:
        raise TypeError("initial state dtypes must agree")
    s = scales(state_scales, jnp.concatenate((x, z)))
    sx, sz = s[: x.size], s[x.size :]
    g = scales(constraint_scales, z)
    return DAEProblem(
        lambda t, u, v, p: tau * problem.rhs(t * tau, u * sx, v * sz, p) / sx,
        lambda t, u, v, p: problem.constraint(t * tau, u * sx, v * sz, p) / g,
        x / sx,
        z / sz,
        lambda t, u, v, p: problem.admissible(t * tau, u * sx, v * sz, p),
    )


def with_integrals(problem, integrand, initial):
    """Append integral states after differential coordinates, before any algebraic ones.

    The integrand uses the original physical RHS signature. Supply a flat
    initial vector, usually zeros. For an extent, use a molar rate on the
    same reactor basis throughout the solve.
    """
    if not isinstance(problem, (ODEProblem, DAEProblem)) or not callable(integrand):
        raise TypeError("expected a problem and a callable integrand")
    dae = isinstance(problem, DAEProblem)
    x = jnp.asarray(problem.initial_x if dae else problem.initial)
    q = jnp.asarray(initial, dtype=x.dtype)
    if q.ndim != 1 or q.size == 0:
        raise ValueError("initial integrals must be a nonempty vector")

    def rhs(t, y, *args):
        state = y[: x.size]
        rates = jnp.asarray(integrand(t, state, *args))
        if rates.shape != q.shape or rates.dtype != q.dtype:
            raise TypeError("integrand must preserve integral vector shape and dtype")
        return jnp.concatenate((problem.rhs(t, state, *args), rates))

    def allowed(t, y, *args):
        return problem.admissible(t, y[: x.size], *args) & jnp.all(jnp.isfinite(y))

    y0 = jnp.concatenate((x, q))
    if dae:
        return DAEProblem(
            rhs,
            lambda t, y, z, p: problem.constraint(t, y[: x.size], z, p),
            y0,
            problem.initial_z,
            allowed,
        )
    return ODEProblem(rhs, y0, allowed)
