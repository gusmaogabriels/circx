"""Finite-inventory BE coordinates for five-step CO oxidation with O2 dissociation at QE."""

import jax
import jax.numpy as jnp
from circx.core.solvers.declared_node import DeclaredNode, build_declared_node
from circx.core.solvers.feasible_root import feasible_root


def coox_factory(mech, total):
    """Validate mass-action factors as well as the packed slots before elimination."""
    fields = (
        "gas_reactant",
        "gas_product",
        "reactants",
        "products",
        "sites_left",
        "sites_right",
        "forward_index",
        "reverse_index",
        "equilibrium_index",
    )
    pattern = (
        ("CO", None, {}, {0: 1}, 1, 0, 0, 1, None),
        ("O2", None, {}, {1: 1}, 1, 0, 2, 3, None),
        (None, None, {1: 1}, {2: 2}, 1, 0, None, None, 4),
        (None, None, {0: 1, 2: 1}, {3: 1}, 0, 1, 5, 6, None),
        (None, "CO2", {3: 1}, {}, 0, 1, 7, 8, None),
    )
    if (
        tuple(mech.gas) != ("CO", "O2", "CO2")
        or tuple(mech.adsorbates) != ("CO*", "O2*", "O*", "CO2*")
        or mech.activity_basis != "mole_fraction"
        or mech.n_slots != 9
        or tuple(mech.equilibrated_steps) != (2,)
        or getattr(mech, "quasi_steady", ())
        or any(
            not step["reversible"]
            or step["denominator"] is not None
            or step["rate_sites"] != step["sites_left"]
            or (step["constraint"] or {}).get("kind") != ("equilibrated" if j == 2 else None)
            for j, step in enumerate(mech.steps)
        )
        or tuple(tuple(s[f] for f in fields) for s in mech.steps) != pattern
    ):
        raise ValueError("coox-inventory requires five-step CO oxidation with step 3 equilibrated")

    def factory(**options):
        finite = options["gas_mode"] == "finite"
        full = build_declared_node(**options)
        certify = build_declared_node(**dict(options, iterations=0))

        def advance(gas, initial, k, dt, beta, divisor, *, seed=None):
            if seed is not None:
                return full.step(gas, initial, k, dt, beta, divisor, seed=seed)
            h = dt / divisor
            inventory = beta if finite else 0.0
            y = gas / total
            a0, b0, o0, d0 = initial
            uptake = h * jnp.stack((k[0], k[2], k[8]))
            release = h * jnp.stack((k[1], k[3], k[7]))

            def reconstruct(pair):
                v, o = pair
                # Eliminate gas. Each net adsorption extent is A - B * coverage.
                denom = 1 + (inventory / total) * uptake * v
                A, B = uptake * v * y / denom, release / denom
                # Coupled CO* and CO2* balances. Expand the determinant to
                # avoid subtracting two large forward/reverse products.
                p, q = 1 + B[0], 1 + B[2]
                x, z = a0 + A[0], d0 + A[2]
                forward, reverse = h * k[5] * o, h * k[6] * v
                det = p * q + p * reverse + q * forward
                a = ((q + reverse) * x + reverse * z) / det
                d = (forward * x + (p + forward) * z) / det
                b = o**2 / (k[4] * v)
                theta = jnp.stack((a, b, o, d))
                xi = b0 + A[1] - B[1] * b - b
                end = (gas + inventory * release * jnp.stack((a, b, d))) / denom
                oxygen = o - o0 - 2 * xi + forward * a - reverse * d
                return jnp.stack((v + theta.sum() - 1, oxygen)), end, theta, xi

            # The reduced equations divide by the endpoint vacancy. A
            # saturated initial surface can still desorb into vacant sites.
            # Start Newton inside its domain without modifying the inventory.
            vacancy = 1 - initial.sum()
            guess = jnp.where(vacancy == 0, 0.5, vacancy)
            pair = feasible_root(
                lambda u: reconstruct(u)[0],
                jnp.stack((guess, o0)),
                jnp.asarray(options["residual_bounds"][3:5], dtype=initial.dtype),
                lambda u: (u[0] > 0) & (u[1] >= 0),
                iterations=options["iterations"],
            )
            _, end, theta, xi = reconstruct(pair)
            # Check all original rows and use their IFT, including gas and
            # signed extent. Never differentiate the seed or project outputs.
            seed = jax.lax.stop_gradient(jnp.concatenate((end, theta, xi[None])))
            return certify.step(gas, initial, k, dt, beta, divisor, seed=seed)

        return DeclaredNode(step=advance, residual=full.residual)

    factory.route_name = "coox-dissociation-elimination"
    return factory
