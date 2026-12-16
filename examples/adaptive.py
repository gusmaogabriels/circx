"""Recover a reaction extent and check its sensitivity on a refined time grid."""

import jax
import jax.numpy as jnp
import numpy as np
import circx


def main():
    jax.config.update("jax_enable_x64", True)
    # A -> B in a closed vessel. State and extent both in mol.
    problem = circx.ODEProblem(
        lambda t, x, k: -k * x, jnp.array([1.0]), admissible=lambda t, x, k: jnp.all(x >= 0)
    )
    model = circx.with_integrals(problem, lambda t, x, k: k * x, jnp.zeros(1))
    pilot = circx.simulate_adaptive(
        model, 1.0, grid=np.linspace(0.0, 2.0, 17), atol=0.001, tangent=1.0, max_refinements=10
    )
    if not pilot.success:
        raise ArithmeticError(pilot.reason)

    def extent(k):
        return circx.simulate(model, k, grid=pilot.grid).states[-1, 1]

    value, derivative = jax.value_and_grad(extent)(1.0)
    np.testing.assert_allclose(
        [value, derivative], [1.0 - np.exp(-2.0), 2.0 * np.exp(-2.0)], atol=0.001
    )
    np.testing.assert_allclose(pilot.solution.states.sum(axis=1), 1.0, atol=1e-11)
    print(
        f"{len(pilot.grid) - 1} steps, {value:.6f} mol reacted, derivative {derivative:.6f} mol s"
    )


if __name__ == "__main__":
    main()
