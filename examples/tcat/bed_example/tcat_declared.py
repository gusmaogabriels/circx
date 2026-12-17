"""Five-step CO oxidation with prescribed inlet and finite interior inventory."""

from copy import deepcopy
from math import isfinite
from numbers import Integral

import jax
import jax.numpy as jnp


from .tcat_coox import coox_factory


def first_failure(checks):
    """Return (endpoint index, stage) for the earliest rejection, or None.

    Call on the host with the result of integrate.with_diagnostics. Step i
    advances row i-1 to i. Row 0 means the full input validation failed
    before stepping. Downstream flags after rejection contain invalid carry.
    Endpoint QE diagnostics are informative and do not reject a trajectory.
    """
    if not bool(checks["input_valid"]):
        return 0, "inputs"
    first = "first_transport_domain" if "first_transport_domain" in checks else "first_cn_domain"
    second = (
        "second_transport_domain" if "second_transport_domain" in checks else "second_cn_domain"
    )
    stages = (
        first,
        "reaction_input_domain",
        "local_root_valid",
        "reaction_inventory_domain",
        second,
    )
    if checks[first].size == 0:
        return None
    index = int(_failure_index(*(checks[name] for name in stages), checks["local_residual"]))
    if index == -1:
        return None
    step, stage = divmod(index, len(stages))
    return step + 1, stages[stage]


@jax.jit
def _failure_index(first, inputs, root, inventory, second, residual):
    passed = jnp.stack((first, inputs, root & jnp.isfinite(residual), inventory, second), axis=1)
    return jnp.where(jnp.all(passed), -1, jnp.argmax(~passed))


def compile_axial_integrator(
    mech,
    bed,
    grid,
    operators,
    velocity="psu-variable",
    rate_basis="per-catalyst-mass",
    *,
    residual_atol=1e-10,
    iterations=40,
    _coordinates=None,
    limited=False,
    smooth=False,
    adaptive_scheme=None,
    max_fraction=1.,
    transport_budget=256,
):
    """Advance with the supplied transport operators and implicit interior exchange.

    Step 3 is quasi-equilibrated during reaction. Transport may move a
    trajectory off that manifold. A rejected step invalidates the trajectory.
    """
    # This example only accepts the exact five steps checked by coox_factory.
    # Columns are R1, R2, R4, R5 and a separate R3 equilibrium extent.
    gas, ads = tuple(mech.gas), tuple(mech.adsorbates)
    steps, slots = deepcopy(tuple(mech.steps)), mech.n_slots
    kinetic, equilibrium = (0, 1, 3, 4), (2,)
    Gk = ((-1, 0, 0, 0), (0, -1, 0, 0), (0, 0, 0, 1))
    Sk = ((1, 0, -1, 0), (0, 1, 0, 0), (0, 0, -1, 0), (0, 0, 1, -1))
    Ge, Se = ((0,), (0,), (0,)), ((0,), (-1,), (2,), (0,))
    ng, ns, ne = len(gas), len(ads), len(equilibrium)
    n = grid.n_nodes
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 3:
        raise ValueError("grid.n_nodes must be a static integer >=3")
    if velocity not in ("psu-variable", "frozen"):
        raise ValueError("unsupported velocity mode")
    if rate_basis not in ("per-catalyst-mass", "per-site"):
        raise ValueError("unsupported rate_basis")
    if grid.convection not in ("upwind2", "upwind1", "centred") or grid.outlet not in (
        "psu",
        "convective",
    ):
        raise ValueError("unsupported transport declaration")
    if tuple(operators["species"]) != gas:
        raise ValueError("operators species order must equal mech.gas")
    scalar_names = ("dt", "concentration_total", "temperature_K", "void_fraction")
    if any(
        not isfinite(float(operators[key])) or float(operators[key]) <= 0 for key in scalar_names
    ):
        raise ValueError(
            "positive finite time, concentration, temperature and void fraction required"
        )
    if not isfinite(float(residual_atol)) or residual_atol <= 0:
        raise ValueError("residual_atol must be positive and finite")
    if operators["void_fraction"] != bed.void_fraction or not 0 < bed.void_fraction < 1:
        raise ValueError("bed/operator void fractions must agree in (0,1)")
    Ct, rho = bed.site_density_mol_per_kg, bed.bulk_density_kg_per_m3
    if not all(isfinite(float(v)) and v > 0 for v in (Ct, rho, bed.length_m)):
        raise ValueError("positive finite site density, bulk density and bed length required")
    dt, total = operators["dt"], operators["concentration_total"]
    beta = rho * Ct / bed.void_fraction
    divisor = Ct if rate_basis == "per-catalyst-mass" else 1.0
    if smooth not in (False, True, "smooth_muscl", "smooth_upwind2"):
        raise ValueError("unknown fixed transport reconstruction")
    if smooth and (not limited or adaptive_scheme is not None):
        raise ValueError("smooth requires limited=True and a fixed schedule")
    if adaptive_scheme is not None and not limited:
        raise ValueError("adaptive_scheme requires limited=True")
    if adaptive_scheme is None and transport_budget != 256:
        raise ValueError("transport_budget requires adaptive_scheme")
    if adaptive_scheme is None and max_fraction != 1.:
        raise ValueError("max_fraction requires adaptive_scheme")
    if limited:
        # No dense transport matrices in the limited solve or its validity gate.
        P = q = G = jnp.asarray(total)
    else:
        P, q = jnp.asarray(operators["P_half"]), jnp.asarray(operators["q_half"])
        G = jnp.asarray(operators["gradient"])
        if P.shape != (ng, n - 1, n - 1) or q.shape != (ng, n - 1) or G.shape != (n - 1, n):
            raise ValueError("transport matrix shapes disagree with the declared grid/species")
        if any(jnp.issubdtype(a.dtype, jnp.complexfloating) for a in (P, q, G)):
            raise TypeError("transport operators must be real")
    if velocity == "psu-variable":
        us0 = operators["superficial_velocity"]
        inert_feed, f_inj = operators["inert_feed_fraction"], operators["injector_fraction"]
        if not (
            isfinite(float(us0))
            and us0 >= 0
            and isfinite(float(inert_feed))
            and 0 < inert_feed <= 1
            and isfinite(float(f_inj))
            and 0 < f_inj <= 1
        ):
            raise ValueError("invalid PSU expansion metadata")
        courant = us0 / bed.void_fraction * dt / grid.spacing(bed.length_m)
        if not limited and courant > 0.9:
            raise ValueError("PSU explicit expansion Courant number exceeds the original 0.9 guard")
        injected = operators["injector_species"]
        if injected is not None and injected not in gas:
            raise ValueError("injector species is absent from mech.gas")
        weight = jnp.asarray([1.0 / f_inj if name == injected else 1.0 for name in gas])
    factory = coox_factory(mech, total)

    def activity(C):
        return C / total

    gas_index = {name: i for i, name in enumerate(gas)}

    def product(step, side, sites, gas_side, theta, y):
        value = jnp.asarray(1.0, theta.dtype)
        for index, power in step[side].items():
            value = value * theta[index] ** power
        value = value * (1.0 - jnp.sum(theta)) ** step[sites]
        if step[gas_side] is not None:
            value = value * y[gas_index[step[gas_side]]]
        return value

    # A common reference for both directions preserves their ratio. Put
    # the inverse change in each kinetic column of BOTH phase balances.
    flux = None if _coordinates is None else jnp.asarray(_coordinates.flux)
    gas_scale = 1.0 if _coordinates is None else _coordinates.gas

    def rates(C, theta, k):
        y = activity(C)
        values = []
        for j, position in enumerate(kinetic):
            s = steps[position]
            forward = k[s["forward_index"]]
            if flux is not None:
                forward = forward / flux[j]
            net = forward * product(s, "reactants", "rate_sites", "gas_reactant", theta, y)
            if s["reverse_index"] is not None:
                reverse = k[s["reverse_index"]]
                if flux is not None:
                    reverse = reverse / flux[j]
                net = net - reverse * product(s, "products", "sites_right", "gas_product", theta, y)
            values.append(net)
        return jnp.stack(values) if values else jnp.zeros((0,), C.dtype)

    def constraints(C, theta, k):
        y = activity(C)
        values = []
        for position in equilibrium:
            s = steps[position]
            K = k[s["equilibrium_index"]]
            pf = product(s, "reactants", "sites_left", "gas_reactant", theta, y)
            pr = product(s, "products", "sites_right", "gas_product", theta, y)
            values.append((K * pf - pr) / (1.0 + K))
        return jnp.stack(values) if values else jnp.zeros((0,), C.dtype)

    def field_valid(C):
        valid = jnp.all(jnp.isfinite(C)) & jnp.all(C >= 0)
        if velocity == "psu-variable":
            valid = valid & jnp.all(total - C @ weight > 0)
        return valid

    def domain(C, theta, k):
        site_limit = 1.0
        valid = (
            field_valid(C)
            & jnp.all(jnp.isfinite(theta))
            & jnp.all(theta >= 0)
            & (jnp.sum(theta) <= site_limit)
            & jnp.all(jnp.isfinite(k))
            & jnp.all(k >= 0)
            & (
                jnp.all(
                    k[
                        jnp.asarray(
                            [steps[i]["equilibrium_index"] for i in equilibrium], dtype=jnp.int32
                        )
                    ]
                    > 0
                )
            )
        )
        return valid

    if flux is not None:
        Gk, Sk = jnp.asarray(Gk) * flux, jnp.asarray(Sk) * flux
    options = {
        "kinetic_rates": rates,
        "constraints": constraints,
        "admissible": domain,
        "gas_kinetic": Gk,
        "surface_kinetic": Sk,
        "gas_equilibrium": Ge,
        "surface_equilibrium": Se,
        "residual_bounds": (residual_atol / gas_scale,) * ng + (residual_atol,) * (ns + ne),
        "initialization": "preserve",
        "iterations": iterations,
    }
    node = factory(**options, gas_mode="prescribed")
    finite = factory(**options, gas_mode="finite")

    def expansion(C):
        non_inert = C @ weight
        inert_local = total - non_inert
        u_local = us0 * total * inert_feed / inert_local
        grad_c, grad_total = G @ C, G @ non_inert
        u_in = u_local[1:]
        drift = -(u_in - us0)[:, None] / bed.void_fraction * grad_c
        expand = -(C[1:] / bed.void_fraction) * (u_in / inert_local[1:] * grad_total)[:, None]
        return drift + expand

    def react(C, theta, k):
        reaction_input = C[1:]
        if not limited and velocity == "psu-variable":
            reaction_input = reaction_input + dt * expansion(C)
        reservoir = node.step(C[0], theta[0], k, dt, beta, divisor)
        inside = jax.vmap(lambda ci, ti: finite.step(ci, ti, k, dt, beta, divisor))(
            reaction_input, theta[1:]
        )
        result = jax.tree.map(lambda a, b: jnp.concatenate((a[None], b)), reservoir, inside)
        updated = result["gas"]
        raw = result["certificate"]["raw_residual"]
        extent = result["kinetic_extent"]
        if flux is not None:
            raw = raw.at[..., :ng].multiply(gas_scale)
            extent = extent * flux
        return {
            "gas": updated,
            "surface": result["surface"],
            "reaction_input_domain": field_valid(reaction_input),
            "raw_residual": raw,
            "valid": jnp.all(result["certificate"]["valid"]),
            "gas_increment": result["gas_increment"],
            "kinetic_extent": extent,
            "equilibrium_extent": result["equilibrium_extent"],
            "constraint_at_inventory_update": result["constraint_at_inventory_update"],
        }

    if limited:
        from .transport import make_transport

        half = make_transport(bed, grid, operators, velocity == "psu-variable",
                              adaptive_scheme=adaptive_scheme, max_fraction=max_fraction,
                              transport_budget=transport_budget, smooth=smooth)

    def transport(C, inlet_mid):
        if limited:
            return half(C, inlet_mid)
        return jnp.einsum("snm,ms->ns", P, C) + q.T * inlet_mid, True

    def advance(k, carry, inlet_mid):
        C, theta, worst, valid = carry
        middle, ok1 = transport(C, inlet_mid)
        full = jnp.vstack((inlet_mid[None, :], middle))
        result = react(full, theta, k)
        updated, ok2 = transport(result["gas"][1:], inlet_mid)
        residual = jnp.max(jnp.abs(result["raw_residual"]))
        after_first_transport = ok1 & field_valid(full)
        after_reaction = field_valid(result["gas"][1:])
        after_second_transport = ok2 & field_valid(updated)
        valid = (
            valid
            & result["valid"]
            & after_first_transport
            & result["reaction_input_domain"]
            & after_reaction
            & after_second_transport
            & jnp.isfinite(residual)
        )
        factor = jax.lax.stop_gradient(jnp.where(valid, 1.0, jnp.nan))
        carry = (
            updated * factor,
            result["surface"] * factor,
            jnp.where(valid, jnp.maximum(worst, residual), jnp.inf),
            valid,
        )
        observed = {
            "local_root_valid": result["valid"],
            "local_residual": residual,
            ("first_transport_domain" if limited else "first_cn_domain"): after_first_transport,
            "reaction_input_domain": result["reaction_input_domain"],
            "reaction_inventory_domain": after_reaction,
            ("second_transport_domain" if limited else "second_cn_domain"): after_second_transport,
        }
        return carry, observed

    def inputs(k, inlet, theta0, c0):
        arrays = tuple(jnp.asarray(a) for a in (k, inlet, theta0, c0))
        if any(jnp.issubdtype(a.dtype, jnp.complexfloating) for a in arrays):
            raise TypeError("real rate, inlet and initial-state arrays required")
        dtype = jnp.result_type(*arrays, P, q, G, 0.0)
        k, inlet, theta0, c0 = (a.astype(dtype) for a in arrays)
        if (
            k.shape != (slots,)
            or inlet.ndim != 2
            or inlet.shape[0] < 1
            or inlet.shape[1] != ng
            or theta0.shape != (n, ns)
            or c0.shape != (n - 1, ng)
        ):
            raise ValueError("k/inlet/theta0/c0 shape or complete derived-slot order mismatch")
        valid = (
            jnp.all(jnp.isfinite(P))
            & jnp.all(jnp.isfinite(q))
            & jnp.all(jnp.isfinite(G))
            & field_valid(inlet)
            & field_valid(c0)
            & jnp.all(
                jax.vmap(lambda C, th: domain(C, th, k))(jnp.vstack((inlet[0:1], c0)), theta0)
            )
        )
        return k, inlet, theta0, c0, valid

    def finish(values, worst, valid):
        factor = jax.lax.stop_gradient(jnp.where(valid, 1.0, jnp.nan))
        return tuple(v * factor for v in values), jnp.where(valid, worst, jnp.inf)

    @jax.jit
    def integrate(k, inlet, theta0, c0):
        k, inlet, theta0, c0, valid = inputs(k, inlet, theta0, c0)

        def body(carry, midpoint):
            carry, _ = advance(k, carry, midpoint)
            return carry, carry[:2]

        (_, _, worst, valid), (cs, ts) = jax.lax.scan(
            body, (c0, theta0, jnp.asarray(0.0, c0.dtype), valid), 0.5 * (inlet[1:] + inlet[:-1])
        )
        fields, worst = finish(
            (jnp.concatenate((c0[None], cs)), jnp.concatenate((theta0[None], ts))), worst, valid
        )
        return fields[0], fields[1], worst

    @jax.jit
    def integrate_outlet(k, inlet, theta0, c0):
        k, inlet, theta0, c0, valid = inputs(k, inlet, theta0, c0)

        def body(carry, midpoint):
            carry, _ = advance(k, carry, midpoint)
            return carry, carry[0][-1]

        (_, _, worst, valid), last = jax.lax.scan(
            body, (c0, theta0, jnp.asarray(0.0, c0.dtype), valid), 0.5 * (inlet[1:] + inlet[:-1])
        )
        fields, worst = finish((jnp.concatenate((c0[-1][None], last)),), worst, valid)
        return fields[0], worst

    @jax.jit
    def with_diagnostics(k, inlet, theta0, c0):
        """Full fields plus local-step and complete-endpoint diagnostics.

        Local arrays have T-1 entries. Endpoint arrays have T entries, including
        raw startup. At node0 endpoint QE is evaluated at the supplied endpoint
        inlet, although its surface was marched against the midpoint. Endpoint
        QE defects are reported, never projected or silently treated as zero.
        """
        k, inlet, theta0, c0, valid = inputs(k, inlet, theta0, c0)
        input_valid = valid

        def body(carry, midpoint):
            carry, observed = advance(k, carry, midpoint)
            return carry, (carry[0], carry[1], observed)

        (_, _, worst, valid), (cs, ts, observed) = jax.lax.scan(
            body, (c0, theta0, jnp.asarray(0.0, c0.dtype), valid), 0.5 * (inlet[1:] + inlet[:-1])
        )
        fields, worst = finish(
            (jnp.concatenate((c0[None], cs)), jnp.concatenate((theta0[None], ts))), worst, valid
        )
        gas_field, surface_field = fields
        full = jnp.concatenate((inlet[:, None, :], gas_field), axis=1)
        endpoint = jax.vmap(jax.vmap(lambda C, th: constraints(C, th, k)))(full, surface_field)
        endpoint_domain = jax.vmap(jax.vmap(lambda C, th: domain(C, th, k)))(full, surface_field)
        details = dict(
            observed,
            input_valid=input_valid,
            endpoint_constraint=endpoint,
            endpoint_qe_within_bounds=jnp.all(
                jnp.isfinite(endpoint) & (jnp.abs(endpoint) <= residual_atol), axis=-1
            ),
            endpoint_domain=endpoint_domain,
            trajectory_valid=valid,
        )
        return gas_field, surface_field, worst, details

    @jax.jit
    def all_outlets(k, inlet, theta0, c0):
        last, _ = integrate_outlet(k, inlet, theta0, c0)
        return last / total

    def outlet(k, inlet, theta0, c0, species):
        if species not in gas_index:
            raise ValueError("requested outlet species is absent from mech.gas")
        return all_outlets(k, inlet, theta0, c0)[:, gas_index[species]]

    outlet.all = all_outlets
    outlet.with_certificate = integrate_outlet
    # Extra component observability for explicit adapter controls. These do not
    # replace the whole-trajectory gate or promise post-transport QE consistency.
    integrate.node = node
    integrate.reaction_step = react
    integrate.with_diagnostics = with_diagnostics
    integrate.inventory_node = finite
    split = "cn-expansion-finite-qe-be-cn" if velocity == "psu-variable" else "cn-finite-qe-be-cn"
    if limited:
        split = "fct-rk2-finite-qe-be-fct-rk2"
    if smooth:
        label = "smooth-upwind2" if smooth == "smooth_upwind2" else "smooth-muscl"
        split = f"{label}-rk2-finite-qe-be-{label}-rk2"
    if adaptive_scheme is not None:
        split = f"adaptive-{adaptive_scheme}-" + split
    integrate.contract = {
        "operator": split,
        "transport_substeps": half.substeps if limited else 1,
        "node_root_route": factory.route_name,
        "chemistry": "coox-inventory",
        "startup": "preserve",
        "gas_mode": "finite-interior-prescribed-inlet",
        "gas_order": gas,
        "adsorbate_order": ads,
        "kinetic_positions": tuple(kinetic),
        "equilibrium_positions": tuple(equilibrium),
        "rate_basis": rate_basis,
        "residual_atol": residual_atol,
        "iterations": iterations,
        "convergence_certificate": "maximum raw augmented local residual; infinity on rejection",
        "endpoint_qe_enforced": False,
        "whole_trajectory_nan_on_failure": True,
    }
    return integrate, outlet
