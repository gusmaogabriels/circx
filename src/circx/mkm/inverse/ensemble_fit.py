"""Bounded experiment batches for full-history least-squares fitting.

Every experiment is evaluated at the same physical parameter vector. The
caller supplies an already weighted residual for its complete history; this
module never splits time windows, resets states, or averages gradients.
Batching changes simultaneous experiment work, not objective weights.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class LeastSquaresTerms(NamedTuple):
    loss: object
    gradient: object
    gauss_newton: object
    valid: object
    n_cases: object


class ObservedLeastSquaresTerms(NamedTuple):
    loss: object
    gradient: object
    observed_hessian: object
    gauss_newton: object
    residual_curvature: object
    valid: object
    n_cases: object


def _validate(parameters, cases, batch_size):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive static integer")
    if (not hasattr(parameters, "dtype") or parameters.ndim != 1
            or parameters.size < 1
            or not jnp.issubdtype(parameters.dtype, jnp.floating)):
        raise ValueError("parameters must be a nonempty real floating vector")
    leaves = jax.tree_util.tree_leaves(cases)
    if not leaves:
        raise ValueError("cases must have at least one numeric array leaf")
    count = None
    for leaf in leaves:
        if (not hasattr(leaf, "dtype") or leaf.ndim < 1
                or not (jnp.issubdtype(leaf.dtype, jnp.number)
                        or jnp.issubdtype(leaf.dtype, jnp.bool_))):
            raise ValueError("each case leaf needs a leading experiment axis")
        if count is None:
            count = leaf.shape[0]
        if leaf.shape[0] != count or count < 1:
            raise ValueError("case leaves need equal nonempty experiment axes")
    return count, min(batch_size, count)


def _residual(residual_fn, p, case):
    r = residual_fn(p, case)
    if (not hasattr(r, "dtype") or r.ndim != 1 or r.size < 1
            or not jnp.issubdtype(r.dtype, jnp.floating)):
        raise ValueError("residual_fn must return a nonempty floating vector")
    return r


def _accumulate(evaluate, initial, cases, count, batch_size):
    """Evaluate bounded chunks, then fold contributions in experiment order.

    Only the current chunk's output contributions are retained. Input case
    arrays are resident. Simultaneous full-history states/Jacobians are bounded
    by batch_size, not by a hard memory cap; use an external resource runner.
    """
    tree_map = jax.tree_util.tree_map

    def add(carry, contribution):
        return tree_map(lambda a, b: a + b, carry, contribution), None

    if batch_size == 1:
        def one(carry, case):
            return add(carry, evaluate(case))
        return jax.lax.scan(one, initial, cases)[0]
    split = (count // batch_size) * batch_size
    chunks = tree_map(lambda a: a[:split].reshape(
        (-1, batch_size) + a.shape[1:]), cases)

    def chunk(carry, batch):
        contributions = jax.vmap(evaluate)(batch)
        return jax.lax.scan(add, carry, contributions)[0], None

    total = jax.lax.scan(chunk, initial, chunks)[0]
    if split < count:
        tail = tree_map(lambda a: a[split:], cases)
        total = jax.lax.scan(add, total, jax.vmap(evaluate)(tail))[0]
    return total


def least_squares_loss(residual_fn, parameters, cases, *, batch_size=1):
    """Return ``0.5 * sum_experiments sum_residuals r**2``.

    Residuals carry fixed observation weights chosen by the caller. A failed
    trajectory must return nonfinite residuals and invalidates the whole loss.
    This primal-only path is useful for an optimizer's actual-loss line search.
    """
    count, width = _validate(parameters, cases, batch_size)
    def evaluate(case):
        r = _residual(residual_fn, parameters, case)
        value = jnp.asarray(.5 * jnp.vdot(r, r), parameters.dtype)
        return jnp.where(jnp.all(jnp.isfinite(r)), value, jnp.nan)
    return _accumulate(evaluate, jnp.zeros((), parameters.dtype), cases, count, width)


def least_squares_terms(residual_fn, parameters, cases, *, batch_size=1):
    """Return full-objective loss, gradient and Gauss--Newton contributions.

    The shared parameter vector is flat; case data may be an array PyTree.
    Each case may contain its own temperature/inlet/time/initial-state inputs.
    The residual callback must propagate the complete physical history and
    its parameter dependencies, including initial states and observations.

    Per-case forward Jacobians avoid a cross-experiment Jacobian. Contributions
    are accumulated in case order across all batch sizes. Parallel arithmetic
    can still differ at roundoff level and must be qualified. ``gauss_newton``
    is sum(J.T @ J), not the exact Hessian, a convergence certificate, a noise
    model, or parameter error bars. Any invalid case rejects all aggregates.
    This module does not impose parameter constraints or choose an optimizer.
    """
    count, width = _validate(parameters, cases, batch_size)
    def evaluate(case):
        def with_residual(p):
            r = _residual(residual_fn, p, case)
            return r, r
        jacobian, r = jax.jacfwd(with_residual, has_aux=True)(parameters)
        values = (.5 * jnp.vdot(r, r), jacobian.T @ r,
                  jacobian.T @ jacobian)
        valid = jnp.all(jnp.isfinite(r)) & jnp.all(jnp.isfinite(jacobian))
        return tuple(jnp.where(valid, jnp.asarray(v, parameters.dtype), jnp.nan)
                     for v in values)
    n = parameters.size
    zero = (jnp.zeros((), parameters.dtype), jnp.zeros((n,), parameters.dtype),
            jnp.zeros((n, n), parameters.dtype))
    loss, gradient, gn = _accumulate(evaluate, zero, cases, count, width)
    valid = (jnp.isfinite(loss) & jnp.all(jnp.isfinite(gradient))
             & jnp.all(jnp.isfinite(gn)))
    return LeastSquaresTerms(loss, gradient, gn, valid, jnp.asarray(count))


def observed_least_squares_terms(residual_fn, parameters, cases, *, batch_size=1):
    """Differentiate the complete squared-residual objective twice in float64.

    Returns ``H = sum(J.T @ J + sum_i r_i * Hessian(r_i))`` in the supplied
    parameter coordinates. Forward-over-forward AD differentiates ``J.T @ r``;
    initialization, nonlinear parameter maps and observation maps inside the
    callback retain their second derivatives. The callback must support two
    forward differentiation levels. This does not repair an inaccurate solver
    or a custom derivative rule that omits those dependencies.

    Residuals carry the exact objective weights, as in ``least_squares_terms``.
    For an equal-experiment mean of own-count half RSS, return each experiment's
    weighted residual divided by ``sqrt(n_experiments * n_active_observations)``.
    Padding or zero-weight channels must not increase that active count.
    This function neither estimates noise nor chooses a degrees-of-freedom rule.

    The raw Hessian is retained, including negative curvature and asymmetry;
    it is not projected to positive definiteness. ``valid`` checks finiteness,
    not derivative accuracy, stationarity or suitability for inversion. No
    covariance, pseudoinverse or confidence interval is computed. Reactor
    execution costs and derivative accuracy require separate qualification.
    """
    count, width = _validate(parameters, cases, batch_size)
    if not jax.config.x64_enabled or parameters.dtype != jnp.float64:
        raise ValueError("observed curvature requires explicitly enabled float64")

    def evaluate(case):
        def gradient_with_aux(p):
            def with_residual(q):
                r = _residual(residual_fn, q, case)
                if r.dtype != jnp.float64:
                    raise ValueError("observed curvature requires float64 residuals")
                return r, r
            jacobian, r = jax.jacfwd(with_residual, has_aux=True)(p)
            return jacobian.T @ r, (r, jacobian)

        hessian, (r, jacobian) = jax.jacfwd(
            gradient_with_aux, has_aux=True)(parameters)
        values = (.5 * jnp.vdot(r, r), jacobian.T @ r, hessian,
                  jacobian.T @ jacobian)
        valid = (jnp.all(jnp.isfinite(r)) & jnp.all(jnp.isfinite(jacobian))
                 & all_finite(values))
        return tuple(jnp.where(valid, v, jnp.nan) for v in values)

    n = parameters.size
    zero = (jnp.zeros((), parameters.dtype), jnp.zeros((n,), parameters.dtype),
            jnp.zeros((n, n), parameters.dtype),
            jnp.zeros((n, n), parameters.dtype))
    loss, gradient, hessian, gn = _accumulate(
        evaluate, zero, cases, count, width)
    correction = hessian - gn
    valid = all_finite((loss, gradient, hessian, gn, correction))
    return ObservedLeastSquaresTerms(
        loss, gradient, hessian, gn, correction, valid, jnp.asarray(count))


def all_finite(values):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(v)) for v in values]))
