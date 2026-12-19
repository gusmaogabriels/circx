"""One differentiated residual evaluation for a least-squares solver."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import local

import jax
import jax.numpy as jnp
import numpy as np


def _vector(x, name):
    if (getattr(x, "ndim", None) != 1 or not x.size
            or not jnp.issubdtype(x.dtype, jnp.floating)):
        raise ValueError(f"{name} must be a nonempty floating vector")


def _callbacks(evaluate):
    """Keep one successful pair per binding and calling thread."""
    state = local()

    def read(parameters, index):
        previous = getattr(state, "last", None)
        state.last = None
        # Host optimizers may change a point in place. Exact bytes also
        # distinguish signed zero, precision changes and one-ulp steps.
        p = np.array(parameters, copy=True, order="C")
        _vector(p, "parameters")
        if jax.dtypes.canonicalize_dtype(p.dtype) != p.dtype:
            raise TypeError("enable JAX_ENABLE_X64=1 for float64 optimizer inputs")
        key = p.dtype, p.shape, p.tobytes()
        if previous is not None and previous[0] == key:
            pair = previous[1]
            state.last = previous
        else:
            pair = tuple(map(np.asarray, jax.device_get(evaluate(p))))
            if np.isfinite(p).all() and all(np.isfinite(a).all() for a in pair):
                state.last = key, pair
        # Some solvers rescale the returned arrays in place for robust loss.
        return pair[index].copy()

    return lambda p: read(p, 0), lambda p: read(p, 1)


@dataclass(frozen=True)
class _ResidualJacobian:
    _evaluate: Callable

    def __call__(self, parameters, /, *args, **kwargs):
        """Return the residual and its dense Jacobian in a single JAX call."""
        return self._evaluate(parameters, *args, **kwargs)

    def bind(self, /, *args, **kwargs):
        """Create separate host callbacks `fun(p), jac(p)` for one experiment.

        Bind numeric PyTrees once outside JIT. Each binding snapshots its
        model inputs, observations, weights and any bounds passed to the
        residual. Bind again for changed inputs. The optimizer supplies a
        real floating parameter vector. Each callback returns a writable
        NumPy copy. Calling either computes both outputs on a miss.

        Each thread retains only its last finite pair at a bitwise identical
        point. Exceptions and nonfinite evaluations discard the previous
        pair. Check both outputs for finiteness before accepting a fit.
        """
        args, kwargs = jax.tree.map(lambda x: jnp.array(x, copy=True), (args, kwargs))
        return _callbacks(lambda p: self(p, *args, **kwargs))


def compile_residual_jacobian(residual_fn, *, mode="forward"):
    """Compile a pure weighted residual and its parameter Jacobian together.

    ``pair = compile_residual_jacobian(residual_fn)`` returns a callable.
    ``r, J = pair(p, *args, **kwargs)`` differentiates the first argument
    of ``residual_fn(p, *args, **kwargs)``. Supply nonempty floating vectors
    for parameters and residuals. Rows of J follow the residual order. The
    function is JIT compiled and compatible with JAX transformations that
    the underlying model supports. Failed trajectories must remain visible
    as nonfinite outputs. The caller controls weighting and feasibility.

    Use forward mode for few parameters or ``mode="reverse"`` for few
    readings. For separate host callbacks use ``fun, jac = pair.bind(*args,
    **kwargs)``. Supply changing numeric inputs explicitly. Keep the model
    function and its closed-over constants immutable. Construct a new
    evaluator for a different function. Prefer a residual-only evaluation
    for a line search that seldom requests the Jacobian.
    """
    if not callable(residual_fn):
        raise TypeError("residual_fn must be callable")
    if mode not in ("forward", "reverse"):
        raise ValueError("mode must be 'forward' or 'reverse'")

    def with_residual(p, /, *args, **kwargs):
        r = residual_fn(p, *args, **kwargs)
        _vector(r, "residual")
        return r, r

    differentiate = jax.jacfwd if mode == "forward" else jax.jacrev
    differentiated = differentiate(with_residual, has_aux=True)

    @jax.jit
    def evaluate(p, /, *args, **kwargs):
        _vector(p, "parameters")
        jacobian, residual = differentiated(p, *args, **kwargs)
        return residual, jacobian

    return _ResidualJacobian(evaluate)
