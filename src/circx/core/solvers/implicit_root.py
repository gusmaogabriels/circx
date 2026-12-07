"""Implicit derivatives of regular, converged nonlinear roots.

This primitive leaves the caller's nonlinear algorithm unchanged. It supports
JVPs and transposed VJPs without differentiating the root iterations. It does
not choose branches, differentiate active-set changes or regularize singular
Jacobians. Callers must handle a failed root and independently assess accuracy.
"""
from numbers import Integral

import jax
import jax.numpy as jnp
from circx.core.solvers.dense_linear import dense_solve as _dense_solve


def implicit_root(residual, initial, solve, residual_scale, *,
                  tangent_batch_size=None, exact_jacobian=None, linear_solve=None,
                  exact_operator=None, has_aux=False):
    """Solve a flat-vector root and differentiate its exact residual.

    ``solve(initial)`` supplies the primal algorithm. ``residual_scale(root,
    defect)`` supplies positive componentwise absolute residual bounds in the
    residual's own units. Nonfinite or unconverged roots return NaNs; this is
    an explicit failure sentinel, not a usable approximate solution. Root
    derivatives are also invalidated on this branch, even for a linear residual
    whose Jacobian remains finite at a NaN state.

    A small residual alone is not a conditioning or solution-error guarantee.
    The tangent system uses the actual residual Jacobian at the returned root,
    never a frozen Newton approximation. The primitive supports regular roots
    inside either scans or adaptive loops; it does not make a dynamic outer
    while-loop reverse-differentiable.

    ``tangent_batch_size`` optionally limits the number of basis directions
    evaluated together while materializing that exact Jacobian. It must be a
    positive integer or ``None`` (the original fully batched path). This bounds
    intermediate seed batches, not the final dense matrix or total memory.
    The nonlinear solve, residual gate and differentiated operator are
    unchanged; no derivative path is frozen or approximated.

    ``exact_jacobian(root)`` optionally supplies the exact residual Jacobian
    with shape ``(initial.size, initial.size)``. This permits structure-aware
    assembly without materializing a full residual basis batch. It must be a
    pure, JAX-differentiable function, including all root and parameter
    dependence needed by higher derivatives. It is not a frozen or approximate
    Newton matrix. The caller must independently validate its mathematical
    correctness; shape validation alone cannot establish that contract.
    This callback cannot be combined with ``tangent_batch_size``. Seed,
    solve-only and residual-scale-only perturbations have zero derivative
    inside an accepted regular-root branch, just as in the default path.

    ``linear_solve(matrix, rhs)`` optionally replaces the dense exact tangent
    solve when ``exact_jacobian`` is supplied. It must solve the full supplied
    matrix, support implicit JVP/VJP and preserve coefficient derivatives.
    Captured arrays are made explicit for nested tracing. This callback is an
    algorithm choice, not an additional mathematical parameter of the root.

    ``exact_operator(root)`` optionally represents the same complete Jacobian
    without assembling a dense matrix. It returns ``(data, finite)`` where
    data is a JAX PyTree and finite is a scalar boolean checking every conceptual
    matrix entry. This requires ``linear_solve(data, rhs)`` and excludes both
    ``exact_jacobian`` and ``tangent_batch_size``. The solve must preserve RHS
    shape/dtype and all coefficient derivatives, including perturbations outside
    a declared sparsity pattern. A full live matvec with custom_linear_solve can
    provide that derivative contract while stopping algorithmic factor caches.
    The representation and its solve require independent validation; metadata
    checks cannot establish mathematical correctness. Residual acceptance,
    failure sentinels and seed/algorithm-only derivative semantics are unchanged.

    ``has_aux=True`` makes ``solve(initial)`` return ``(root, diagnostics)`` and
    this primitive return the same pair after applying the original root gate.
    Diagnostics are a fixed PyTree of floating or complex array leaves with
    zero derivatives. Integer and Boolean leaves are rejected: encode a bounded
    correction count explicitly in a real floating dtype with adequate integer
    precision. For example, an int32 count bounded by 24 is exactly represented
    by float32 or float64. No nonlinear iteration is repeated to obtain aux.
    Diagnostics do not participate in root acceptance and may be nonfinite on
    failure; a finite diagnostic does not establish a converged or accurate root.
    On failure, differentiate a diagnostics-only projection if its zero
    derivatives are needed. A joint pullback containing an invalid root is
    undefined and can propagate NaNs through zero cotangents.
    This is an opt-in root-local diagnostic contract, not trajectory-wide inner
    PSSH call accounting or a convergence-controller change.
    """
    if not isinstance(has_aux, bool):
        raise TypeError('has_aux must be a static boolean')
    if exact_operator is not None:
        if not callable(exact_operator):
            raise TypeError('exact_operator must be callable or None')
        if exact_jacobian is not None or tangent_batch_size is not None:
            raise ValueError('exact_operator excludes exact_jacobian and tangent_batch_size')
        if not callable(linear_solve):
            raise TypeError('exact_operator requires a callable linear_solve')
        return _implicit_root_exact_operator(
            residual, initial, solve, residual_scale, exact_operator, linear_solve,
            has_aux=has_aux)

    if linear_solve is not None:
        if not callable(linear_solve):
            raise TypeError('linear_solve must be callable or None')
        if exact_jacobian is None:
            raise ValueError('linear_solve requires exact_jacobian')
    if tangent_batch_size is not None:
        if (isinstance(tangent_batch_size, bool)
                or not isinstance(tangent_batch_size, Integral)
                or tangent_batch_size <= 0):
            raise ValueError('tangent_batch_size must be a positive integer or None')
        tangent_batch_size = int(tangent_batch_size)

    if exact_jacobian is not None:
        if not callable(exact_jacobian):
            raise TypeError('exact_jacobian must be callable or None')
        if tangent_batch_size is not None:
            raise ValueError(
                'exact_jacobian cannot be combined with tangent_batch_size')
        return _implicit_root_exact_jacobian(
            residual, initial, solve, residual_scale, exact_jacobian, linear_solve,
            has_aux=has_aux)

    def solve_root(equations, guess):
        if has_aux:
            root, aux = _checked_root_aux(solve(guess))
        else:
            root = solve(guess)
        defect = equations(root)
        scale = residual_scale(root, defect)
        valid = (jnp.all(jnp.isfinite(root))
                 & jnp.all(jnp.isfinite(defect))
                 & jnp.all(jnp.isfinite(scale))
                 & jnp.all(scale > 0)
                 & jnp.all(jnp.abs(defect) <= scale))
        if has_aux:
            return jnp.where(valid, root, jnp.full_like(root, jnp.nan)), aux
        return jnp.where(valid, root, jnp.full_like(root, jnp.nan))

    def tangent_solve(linear, rhs):
        if tangent_batch_size is None:
            matrix = jax.jacfwd(linear)(jnp.zeros_like(rhs))
        else:
            # `linear` is the residual linearized at the converged root.
            # Each mapped output is a Jacobian COLUMN; lax.map stacks those
            # outputs as rows. Keep the transpose even for nonsymmetric roots.
            columns = jax.lax.map(
                linear, jnp.eye(rhs.size, dtype=rhs.dtype),
                batch_size=tangent_batch_size)
            matrix = columns.T
        return _dense_solve(matrix, rhs)

    if has_aux:
        value, aux = jax.lax.custom_root(
            residual, initial, solve_root, tangent_solve, has_aux=True)
    else:
        value = jax.lax.custom_root(residual, initial, solve_root, tangent_solve)
    # custom_root differentiates the residual, not the primal acceptance gate.
    # A rejected root can otherwise have a finite derivative when that residual
    # is linear. Multiply by a nondifferentiable failure sentinel so both JVP
    # and VJP reject it. The accepted branch is exactly multiplication by one;
    # auxiliary diagnostics retain their separate zero-tangent contract.
    factor = jax.lax.stop_gradient(jnp.where(
        jnp.all(jnp.isfinite(value)), jnp.ones_like(value),
        jnp.full_like(value, jnp.nan)))
    value = value * factor
    return (value, aux) if has_aux else value


def _implicit_root_exact_jacobian(residual, initial, solve, residual_scale,
                                  exact_jacobian, linear_solve, *, has_aux=False):
    """IFT rule with an explicit, differentiable exact Jacobian builder."""
    if jnp.ndim(initial) != 1:
        raise ValueError('exact_jacobian requires a flat-vector initial state')
    expected_shape = (initial.size, initial.size)

    def checked_jacobian(root):
        matrix = jnp.asarray(exact_jacobian(root))
        if matrix.shape != expected_shape:
            raise ValueError(
                f'exact_jacobian must return shape {expected_shape}, '
                f'got {matrix.shape}')
        return matrix

    # Each closure may contain different traced values. Convert all four
    # independently, including nondifferentiable arrays such as LU pivots.
    # Leaving such a value in a Python closure can leak an outer-loop tracer
    # into a staged constant even though its tangent is necessarily zero.
    equations, equation_args = _closure_convert_all(residual, initial)
    algorithm, algorithm_args = _closure_convert_all(solve, initial)
    bounds, bound_args = _closure_convert_all(
        residual_scale, initial, jnp.zeros_like(initial))
    jacobian, jacobian_args = _closure_convert_all(checked_jacobian, initial)
    if linear_solve is None:
        tangent_solver, solver_args = _dense_solve, ()
    else:
        def checked_linear_solve(matrix, rhs):
            value = jnp.asarray(linear_solve(matrix, rhs))
            if value.shape != rhs.shape:
                raise ValueError('linear_solve must return the same shape as rhs')
            if value.dtype != jnp.result_type(matrix, rhs):
                raise TypeError('linear_solve must preserve the promoted solve dtype')
            return value
        tangent_solver, solver_args = _closure_convert_all(
            checked_linear_solve, jnp.eye(initial.size, dtype=initial.dtype), initial)

    @jax.custom_jvp
    def root(seed, equation_args, algorithm_args, bound_args, jacobian_args, solver_args):
        if has_aux:
            value, aux = _checked_root_aux(algorithm(seed, *algorithm_args))
        else:
            value = algorithm(seed, *algorithm_args)
        defect = equations(value, *equation_args)
        scale = bounds(value, defect, *bound_args)
        valid = (jnp.all(jnp.isfinite(value))
                 & jnp.all(jnp.isfinite(defect))
                 & jnp.all(jnp.isfinite(scale))
                 & jnp.all(scale > 0)
                 & jnp.all(jnp.abs(defect) <= scale))
        if has_aux:
            return jnp.where(valid, value, jnp.full_like(value, jnp.nan)), aux
        return jnp.where(valid, value, jnp.full_like(value, jnp.nan))

    @root.defjvp
    def root_jvp(primals, tangents):
        _, equation_args, _, _, jacobian_args, solver_args = primals
        _, equation_tangents, _, _, _, _ = tangents
        # Re-enter the custom primitive so outer AD uses the implicit root
        # derivative, never differentiation through iterations or a frozen root.
        if has_aux:
            value, aux = root(*primals)
        else:
            value = root(*primals)
        _, rhs = jax.jvp(
            lambda args: equations(value, *args),
            (equation_args,), (equation_tangents,))
        matrix = jacobian(value, *jacobian_args)
        tangent = -tangent_solver(matrix, rhs, *solver_args)
        valid = (jnp.all(jnp.isfinite(value))
                 & jnp.all(jnp.isfinite(matrix)))
        # A primal-dependent multiplier preserves linearity in the tangent,
        # which is required to transpose this rule into a VJP.
        factor = jnp.where(valid, jnp.ones_like(value),
                           jnp.full_like(value, jnp.nan))
        if has_aux:
            aux_tangent = jax.tree_util.tree_map(jnp.zeros_like, aux)
            return (value, aux), (factor*tangent, aux_tangent)
        return value, factor*tangent

    return root(initial, tuple(equation_args), tuple(algorithm_args),
                tuple(bound_args), tuple(jacobian_args), tuple(solver_args))


def _checked_root_aux(result):
    """Accept only zero-tangent-compatible diagnostic leaves, without replay."""
    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError('has_aux solve must return a (root, diagnostics) tuple')
    value, diagnostics = result

    def checked(leaf):
        array = jnp.asarray(leaf)
        if not jnp.issubdtype(array.dtype, jnp.inexact):
            raise TypeError(
                'diagnostics must have floating or complex dtype; '
                'encode bounded integer counts explicitly as real floating arrays')
        return jax.lax.stop_gradient(array)

    return value, jax.tree_util.tree_map(checked, diagnostics)


def _closure_convert_all(function, *example_args):
    """Make every captured array an explicit argument, including integer data.

    ``jax.closure_convert`` hoists potentially perturbed values only. Integer
    pivots or Boolean masks computed by an enclosing traced loop can therefore
    remain hidden in its converted closure. A custom derivative nested in that
    loop must instead receive those values explicitly too. Public JAX staging
    and extension APIs expose the complete constant list without testing tracer
    subclasses or relying on JAX's private perturbation heuristics.
    """
    from jax.extend import core

    closed, output_shapes = jax.make_jaxpr(function, return_shape=True)(*example_args)
    original = closed.jaxpr
    explicit = original.replace(
        constvars=(), invars=(*original.constvars, *original.invars))
    evaluate = core.jaxpr_as_fun(core.ClosedJaxpr(explicit, ()))
    input_tree = jax.tree_util.tree_structure(example_args)
    output_tree = jax.tree_util.tree_structure(output_shapes)
    argument_count = len(example_args)

    def converted(*arguments_and_constants):
        arguments = arguments_and_constants[:argument_count]
        constants = arguments_and_constants[argument_count:]
        flat_arguments, actual_tree = jax.tree_util.tree_flatten(arguments)
        if actual_tree != input_tree:
            raise TypeError('closure-converted inputs must preserve their pytree structure')
        return jax.tree_util.tree_unflatten(
            output_tree, evaluate(*constants, *flat_arguments))

    return converted, tuple(closed.consts)


def _implicit_root_exact_operator(residual, initial, solve, residual_scale,
                                  exact_operator, linear_solve, *, has_aux=False):
    """Private opt-in IFT representation; defaults above remain unchanged.

    exact_operator(root) returns (data_pytree, finite_scalar_bool). data defines
    the complete exact residual Jacobian; finite must inspect every conceptual
    entry without consulting a tangent RHS. linear_solve(data,rhs) must preserve
    all coefficient/root paths through its full differentiable matvec, including
    off-pattern perturbations. This contract is not certified by shape checks.
    """
    if jnp.ndim(initial) != 1:
        raise ValueError('exact_operator requires a flat-vector initial state')

    def checked_operator(value):
        data, finite = exact_operator(value)
        finite = jnp.asarray(finite)
        if finite.shape != () or finite.dtype != jnp.bool_:
            raise TypeError('exact_operator finite flag must be a scalar boolean')
        return data, finite

    def checked_solve(data, rhs):
        value = jnp.asarray(linear_solve(data, rhs))
        if value.shape != rhs.shape or value.dtype != rhs.dtype:
            raise TypeError('operator solve must preserve RHS shape and dtype')
        return value

    equations, equation_args = _closure_convert_all(residual, initial)
    algorithm, algorithm_args = _closure_convert_all(solve, initial)
    bounds, bound_args = _closure_convert_all(
        residual_scale, initial, jnp.zeros_like(initial))
    operator, operator_args = _closure_convert_all(checked_operator, initial)
    # Abstract operands only: no additional physical Jacobian is evaluated in
    # the primal algorithm to discover the operator's PyTree shapes.
    example_data = jax.eval_shape(lambda value: checked_operator(value)[0], initial)
    tangent_solver, solver_args = _closure_convert_all(checked_solve, example_data, initial)

    @jax.custom_jvp
    def root(seed, equation_args, algorithm_args, bound_args, operator_args, solver_args):
        if has_aux:
            value, aux = _checked_root_aux(algorithm(seed, *algorithm_args))
        else:
            value = algorithm(seed, *algorithm_args)
        defect = equations(value, *equation_args)
        scale = bounds(value, defect, *bound_args)
        valid = (jnp.all(jnp.isfinite(value))
                 & jnp.all(jnp.isfinite(defect))
                 & jnp.all(jnp.isfinite(scale))
                 & jnp.all(scale > 0)
                 & jnp.all(jnp.abs(defect) <= scale))
        if has_aux:
            return jnp.where(valid, value, jnp.full_like(value, jnp.nan)), aux
        return jnp.where(valid, value, jnp.full_like(value, jnp.nan))

    @root.defjvp
    def root_jvp(primals, tangents):
        _, equation_args, _, _, operator_args, solver_args = primals
        _, equation_tangents, _, _, _, _ = tangents
        if has_aux:
            value, aux = root(*primals)
        else:
            value = root(*primals)
        _, rhs = jax.jvp(lambda args: equations(value, *args),
                         (equation_args,), (equation_tangents,))
        data, finite = operator(value, *operator_args)
        tangent = -tangent_solver(data, rhs, *solver_args)
        valid = jnp.all(jnp.isfinite(value)) & finite
        factor = jnp.where(valid, jnp.ones_like(value), jnp.full_like(value, jnp.nan))
        if has_aux:
            aux_tangent = jax.tree_util.tree_map(jnp.zeros_like, aux)
            return (value, aux), (factor*tangent, aux_tangent)
        return value, factor*tangent

    return root(initial, tuple(equation_args), tuple(algorithm_args),
                tuple(bound_args), tuple(operator_args), tuple(solver_args))
