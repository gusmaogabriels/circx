"""Explicit traced replay captures without converting fixed data to operands.

The replay is an algorithmic root reconstruction, not the differentiated
physical residual. Its captured tracers (including integer and Boolean values)
must cross the custom-VJP boundary explicitly. Concrete captured arrays remain
closed constants, preserving the staging distinction of the original solver.
This does not alter root tolerances, derivatives, or the mathematical residual.
Qualified against the pinned JAX version; not a general compiler-equivalence
guarantee. The caller must retain replay and full-gradient acceptance gates.
"""
import jax


def closure_convert_replay(function, *example_args):
    from jax.extend import core

    closed, output_shapes = jax.make_jaxpr(function, return_shape=True)(*example_args)
    original = closed.jaxpr
    traced = tuple(isinstance(value, jax.core.Tracer) for value in closed.consts)
    dynamic_vars = tuple(var for var, live in zip(original.constvars, traced) if live)
    fixed_vars = tuple(var for var, live in zip(original.constvars, traced) if not live)
    dynamic_values = tuple(value for value, live in zip(closed.consts, traced) if live)
    fixed_values = tuple(value for value, live in zip(closed.consts, traced) if not live)
    explicit = original.replace(constvars=fixed_vars,
                                invars=(*dynamic_vars, *original.invars))
    evaluate = core.jaxpr_as_fun(core.ClosedJaxpr(explicit, fixed_values))
    input_tree = jax.tree_util.tree_structure(example_args)
    output_tree = jax.tree_util.tree_structure(output_shapes)
    count = len(example_args)

    def converted(*arguments_and_constants):
        arguments = arguments_and_constants[:count]
        constants = arguments_and_constants[count:]
        flat_arguments, actual_tree = jax.tree_util.tree_flatten(arguments)
        if actual_tree != input_tree:
            raise TypeError('Replay-converted inputs must preserve their pytree structure')
        return jax.tree_util.tree_unflatten(output_tree,
                                          evaluate(*constants, *flat_arguments))

    return converted, dynamic_values
