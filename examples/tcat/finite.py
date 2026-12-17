"""Compare a finite pair with a faster pair at the same equilibrium ratio."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from tcat_kinetics import mechanism

from circx.mkm.reactors.tcat_declared import compile_axial_integrator
from .run import DEFAULT_SPEC, experiment, switch_operators


def main():
    _, run = experiment()
    mech = mechanism.from_document(json.loads(DEFAULT_SPEC.read_bytes()))
    grid, ops = switch_operators((mech, run), "upwind2")
    solve, _ = compile_axial_integrator(
        mech, run.bed, grid, ops, rate_basis="per-site", chemistry="finite",
        scheme="inventory", transport_substeps=4,
    )
    if solve.contract["equilibrium_positions"] or mech.n_slots != 10:
        raise ValueError("Expected five kinetic pairs")
    total = ops["concentration_total"]
    inlet = jnp.zeros((200, 3)).at[:, 1].set(.18 * total).at[100:, 0].set(.045 * total)
    surface = jnp.zeros((grid.n_nodes, 4))
    gas = jnp.zeros((grid.n_nodes - 1, 3))
    step = mech.steps[2]
    pair = jnp.array([step["forward_index"], step["reverse_index"]])

    def pulse(log_speed):
        # All ratios equal one, including the closure row.
        k = jnp.ones(mech.n_slots).at[pair].set(jnp.exp(log_speed))
        _, theta, error = solve(k, inlet, surface, gas)
        return theta[-1, 1, mech.adsorbates.index("O*")], error

    responses = []
    for speed in (1., 10.):
        (value, error), (slope, _) = jax.jvp(pulse, (jnp.log(speed),), (1.,))
        if not float(error) <= 1e-10 or not np.isfinite([value, slope]).all():
            raise ArithmeticError("Refine the grid and check the local balance")
        responses.append(float(value))
        print(f"speed {speed:g}  O* {value:.8g}  dO*/dlog(speed) {slope:.8g}  residual {error:.3g}")
    if np.isclose(*responses):
        raise ArithmeticError("Expected a resolvable kinetic response")


if __name__ == "__main__":
    main()
