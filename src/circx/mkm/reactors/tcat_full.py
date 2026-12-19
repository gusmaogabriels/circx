"""Full finite-rate TCAT method of lines, without chemical reduction.

This adapter consumes a *parsed TCAT* Mechanism (not circx.mkm.Mechanism).
Every adsorbate is a differential state at every node. Gas node zero is the
prescribed inlet; all other gas nodes are differential states. Vacancy is the
site-balance remainder, never an equilibrium or quasi-steady reconstruction.

The default, explicitly isothermal mode implements ``adaptive.mol_rhs``'s
transport, inlet interpolation, activity conversion and PSU velocity formula.
For nonisothermal work the caller must provide temperature, rate and transport
callbacks. In particular, merely inserting a local temperature into the old
constant-total-concentration velocity formula is NOT an energy/flow model.
No energy equation is supplied here. A larger coupled model can embed this
chemical state and supply its own temperature/transport and energy balance.

Nothing in this module integrates, projects, clips, selects equilibrium rows,
or changes the process-wide JAX precision setting. Component/trajectory and
derivative qualification remain the caller's responsibility.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from typing import Callable

import jax
import jax.numpy as jnp

from ...core.integration.transport import muscl_faces as _muscl_faces, smooth_upwind2_faces


def _positive(value, name):
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError(name + ' must be positive and finite')
    return value


def _structure(mech):
    """Check ordinary finite mass-action rows before tracing any rate slot."""
    gas, ads = tuple(mech.gas), tuple(mech.adsorbates)
    steps = deepcopy(tuple(mech.steps))
    slots = mech.n_slots
    if (not gas or not ads or not steps or len(set(gas)) != len(gas)
            or len(set(ads)) != len(ads)):
        raise ValueError('nonempty, uniquely ordered species and reactions required')
    if isinstance(slots, bool) or not isinstance(slots, Integral) or slots < 1:
        raise ValueError('n_slots must include all free and derived rate constants')
    if getattr(mech, 'quasi_steady', ()) or getattr(mech, 'equilibrated_steps', ()):
        raise ValueError('full finite kinetics refuses QE/QSS declarations')
    if mech.activity_basis not in ('mole_fraction', 'partial_pressure', 'concentration'):
        raise ValueError('unsupported activity basis')
    _positive(mech.gas_constant, 'gas constant')
    gas_index = {name: i for i, name in enumerate(gas)}

    def slot(index):
        if (isinstance(index, bool) or not isinstance(index, Integral)
                or not 0 <= index < slots):
            raise ValueError('every kinetic term needs a valid live rate slot')

    for step in steps:
        # Older parsed TCAT finite mechanisms spell this only ``sites_left``.
        # An explicitly different exponent still denotes an unsupported lump.
        step.setdefault('rate_sites', step['sites_left'])
        declaration = step.get('constraint')
        if (step.get('equilibrium_index') is not None
                or (declaration and (declaration.get('kind') == 'equilibrated'
                                     or declaration.get('equilibrated', False)))):
            raise ValueError('full finite kinetics refuses equilibrated reactions')
        if declaration and declaration.get('kind') not in ('fixed', 'thermodynamic_closure'):
            raise ValueError('unsupported finite-rate constraint declaration')
        if (step.get('forward_unit', False) or step.get('reverse_unit', False)
                or step.get('denominator') is not None
                or step['rate_sites'] != step['sites_left']):
            raise ValueError('full elementary kinetics refuses reduced/lumped rate laws')
        for key in ('sites_left', 'sites_right', 'rate_sites'):
            power = step[key]
            if isinstance(power, bool) or not isinstance(power, Integral) or power < 0:
                raise ValueError('nonnegative integer vacancy powers required')
        for side in ('reactants', 'products'):
            for index, power in step[side].items():
                if (isinstance(index, bool) or not isinstance(index, Integral)
                        or not 0 <= index < len(ads) or isinstance(power, bool)
                        or not isinstance(power, Integral) or power < 0):
                    raise ValueError('adsorbate factors require valid indices and integer powers')
        for side in ('gas_reactant', 'gas_product'):
            if step[side] is not None and step[side] not in gas_index:
                raise ValueError('reaction refers to an absent gas species')
        # This adapter uses one site per stored adsorbate, as does native TCAT.
        if (sum(step['reactants'].values()) + step['sites_left']
                != sum(step['products'].values()) + step['sites_right']):
            raise ValueError('elementary reaction does not conserve declared sites')
        slot(step['forward_index'])
        if step['reversible']:
            slot(step['reverse_index'])
        elif step['reverse_index'] is not None:
            raise ValueError('irreversible reaction has a reverse rate slot')
    return gas, ads, steps, int(slots), gas_index


def _transport_coefficients(dispersion, velocity, grid, length, void):
    """Native TCAT stencils, computed in Python doubles, without upstream import.

    Arrays are converted to the live state dtype only inside the callback.
    This preserves the declared outlet, including the legacy ``psu`` closure
    that drops its convective term. It does not silently repair that model.
    """
    n = grid.n_nodes
    dz = length / (n - 1)
    u = velocity / void
    matrices, boundaries = [], []
    for dispersion_i in dispersion:
        A = [[0. for _ in range(n - 1)] for _ in range(n - 1)]
        b = [0. for _ in range(n - 1)]

        def add(row, col, value):
            if col == 0:
                b[row - 1] += value
            else:
                A[row - 1][col - 1] += value

        for i in range(1, n):
            last = i == n - 1
            add(i, i, -2. * dispersion_i / dz ** 2)
            if last:
                add(i, i - 1, 2. * dispersion_i / dz ** 2)
            else:
                add(i, i - 1, dispersion_i / dz ** 2)
                add(i, i + 1, dispersion_i / dz ** 2)
            if last and grid.outlet == 'psu':
                continue
            if grid.convection == 'centred' or (grid.convection == 'upwind2' and i == 1):
                if last:
                    add(i, i, -u / dz)
                    add(i, i - 1, u / dz)
                else:
                    add(i, i + 1, -u / (2 * dz))
                    add(i, i - 1, u / (2 * dz))
            elif grid.convection == 'upwind1' or i == 1:
                add(i, i, -u / dz)
                add(i, i - 1, u / dz)
            else:
                add(i, i, -3. * u / (2 * dz))
                add(i, i - 1, 4. * u / (2 * dz))
                add(i, i - 2, -u / (2 * dz))
        matrices.append(A)
        boundaries.append(b)
    return matrices, boundaries


def _native_transport(bed, grid, operators, gas, velocity, *, muscl=False, smooth_upwind2=False):
    """Explicit isothermal transport; no temperature inference or cached rates."""
    if smooth_upwind2 and (muscl or grid.outlet != 'psu'):
        raise ValueError('smooth_upwind2 requires the psu outlet and a single reconstruction')
    total = _positive(operators['concentration_total'], 'total concentration')
    us = float(operators['superficial_velocity'])
    if not isfinite(us) or us < 0:
        raise ValueError('superficial velocity must be finite and nonnegative')
    void = _positive(operators['void_fraction'], 'void fraction')
    if void != bed.void_fraction:
        raise ValueError('bed and operator void fractions differ')
    dispersion = tuple(float(v) for v in operators['dispersion'])
    if len(dispersion) != len(gas) or any(not isfinite(v) or v < 0 for v in dispersion):
        raise ValueError('one finite nonnegative dispersion per gas required')
    gradient = tuple(tuple(float(v) for v in row) for row in operators['gradient'])
    if (len(gradient) != grid.n_nodes - 1
            or any(len(row) != grid.n_nodes for row in gradient)
            or any(not isfinite(v) for row in gradient for v in row)):
        raise ValueError('gradient must be finite with shape (nodes-1,nodes)')
    fraction = float(operators['injector_fraction'])
    inert_feed = float(operators['inert_feed_fraction'])
    if not (0 < fraction <= 1 and 0 < inert_feed <= 1):
        raise ValueError('injector and inert-feed fractions must lie in (0,1]')
    injected = operators['injector_species']
    if injected is not None and injected not in gas:
        raise ValueError('injector species is absent')
    weights = tuple(1. / fraction if name == injected else 1. for name in gas)
    length = float(bed.length_m)
    dz = length / (grid.n_nodes - 1)
    matrices, boundaries = _transport_coefficients(
        dispersion, 0. if muscl or smooth_upwind2 else us, grid, length, void)

    def transport(t, z, temperature, c_full, parameters, forcing):
        del t, z, temperature, parameters, forcing
        A, b, G = (jnp.asarray(v, dtype=c_full.dtype)
                   for v in (matrices, boundaries, gradient))
        c = c_full[1:]
        dc = jnp.einsum('snm,ms->ns', A, c) + b.T * c_full[0]
        non_inert = c_full @ jnp.asarray(weights, dtype=c_full.dtype)
        inert = total - non_inert
        if smooth_upwind2:
            # Reconstruct the dimensionless flux, including variable velocity,
            # exactly once. The existing matrix now supplies dispersion only.
            flux = c_full / total
            if velocity == 'psu-variable':
                flux = flux * (inert_feed * total / inert)[:, None]
            faces = smooth_upwind2_faces(flux)
            dc = dc + (us * total / (void * dz)) * (faces[:-1] - faces[1:])
        elif muscl:
            # Shared face fluxes discretize -d(u*c)/dz, including the spatial
            # variation of u. Dispersion above retains the native closure.
            face = _muscl_faces(c_full, jnp.asarray(weights, dtype=c_full.dtype), total)
            if velocity == 'psu-variable':
                face_inert = total - face @ jnp.asarray(weights, dtype=c_full.dtype)
                speed = (us * total * inert_feed / face_inert)[:, None]
            else:
                speed = us
            flux = speed * face
            convection = (flux[:-1] - flux[1:]) / (void * dz)
            if grid.outlet == 'psu':
                convection = convection.at[-1].set(0.)
            dc = dc + convection
        elif velocity == 'psu-variable':
            u_local = us * total * inert_feed / inert
            grad_c, grad_total = G @ c_full, G @ non_inert
            u_in = u_local[1:]
            drift = -(u_in - us)[:, None] / void * grad_c
            expand = -(c_full[1:] / void) * (u_in / inert[1:] * grad_total)[:, None]
            dc = dc + drift + expand
        return dict(gas_rhs=dc, concentration_total=jnp.asarray(total, c_full.dtype),
                    inert=inert, valid=jnp.all(inert > 0) if velocity == 'psu-variable'
                    else jnp.all(inert >= 0))

    return transport


@dataclass(frozen=True)
class FullTCATModel:
    """Callbacks for a generic ODE integrator; state has no redundant clock.

    ``args=(physical_parameters, inlet_t, inlet_c)`` is an arbitrary JAX PyTree
    in its first element. ``pack`` requires explicit initial arrays; it never
    equilibrates them. ``admissible`` is an accepted-state certificate, not a
    clip or a restriction on intermediate Newton iterates.
    """
    rhs: Callable
    admissible: Callable
    fields: Callable
    pack: Callable
    unpack: Callable
    state_size: int
    layout: tuple
    gas_species: tuple
    adsorbates: tuple
    n_rate_slots: int
    temperature_mode: str

    def schur_layout(self):
        """Return the gas/surface layout for opt-in implicit linear solves.

        Pass this object as ``newton_linear_layout`` to ``qb_ode.build_integrator``.
        For the exact Radau3 derivative, additionally use ``stage_ad="implicit"``,
        ``stage_jacobian="blocks"`` and ``stage_linear_solve=layout.lift_stages(3).solve``.
        The stage count must match the chosen tableau.
        """
        from ...core.solvers.gas_surface import GasSurfaceLayout
        _, gases, nodes, surfaces = self.layout
        return GasSurfaceLayout(nodes, gases, surfaces)


def build_full_model(mech, bed, grid, operators, *, temperature=None,
                     rate_constants=None, transport=None,
                     velocity='psu-variable', rate_basis='per-catalyst-mass'):
    """Build a full finite-rate method-of-lines model from parsed TCAT inputs.

    Default mode: ``args[0]`` is the complete live rate-slot vector; temperature
    and hydrodynamic properties are explicitly isothermal experiment metadata.
    No forward/reverse ratio replaces a differential equation.

    Passing transport="muscl-minmod" explicitly selects a different isothermal
    convection operator. It reconstructs the upstream gas composition at each
    face with minmod slopes and an inert-inventory bound and evaluates the local velocity
    at that composition. The model's diffusion and PSU outlet convention are
    retained. TCAT's original grid stencil is the default.

    Passing transport="smooth_upwind2" selects smooth second-order upwind
    reconstruction of the dimensionless advective flux at the PSU outlet
    convention. Check admissibility at every accepted implicit step.

    Optional live constitutive callbacks (``forcing=(inlet_t,inlet_c)``):

    * temperature(t, z, state, p, forcing) -> scalar or (nodes,) kelvin;
    * rate_constants(t, z, T, state, p, forcing) -> (slots,) or (nodes,slots);
    * transport(t, z, T, gas, p, forcing) -> dict with gas_rhs (nodes-1,gases),
      concentration_total scalar or (nodes,), and scalar boolean valid.
      Optional inert (nodes,) declares the transport's inert inventory;
      otherwise it is total minus the sum of the explicitly modeled gases.

    ``gas`` includes the prescribed inlet. The transport callback supplies ONLY
    transport, not reaction sources; this adapter adds gas/surface chemistry.
    Any custom temperature callback requires both other callbacks explicitly.
    They are evaluated at every RHS call and remain differentiable in p/state.
    The transport callback owns its nonisothermal flow/boundary law, and its
    ``valid`` flag must certify any additional constitutive-domain conditions.
    Site density and bed geometry are fixed here. An energy equation, fitted
    geometry/site density, multiple site types and reduced mechanisms are not
    implemented by this adapter.
    """
    gas, ads, steps, slots, gas_index = _structure(mech)
    activity_basis, gas_constant = mech.activity_basis, float(mech.gas_constant)
    n, ng, ns = grid.n_nodes, len(gas), len(ads)
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 3:
        raise ValueError('grid needs a static integer node count >=3')
    if grid.convection not in ('upwind1', 'upwind2', 'centred') or grid.outlet not in ('psu', 'convective'):
        raise ValueError('unsupported native transport stencil or outlet')
    if velocity not in ('psu-variable', 'frozen') or rate_basis not in ('per-site', 'per-catalyst-mass'):
        raise ValueError('unsupported velocity mode or rate basis')
    if tuple(operators['species']) != gas:
        raise ValueError('operator species order differs from mechanism')
    length = _positive(bed.length_m, 'bed length')
    void = _positive(bed.void_fraction, 'void fraction')
    if void >= 1:
        raise ValueError('void fraction must lie in (0,1)')
    site_density = _positive(bed.site_density_mol_per_kg, 'site density')
    density = _positive(bed.bulk_density_kg_per_m3, 'bulk density')
    divisor = site_density if rate_basis == 'per-catalyst-mass' else 1.
    coupling = density / void
    if rate_basis == 'per-site':
        coupling = coupling * site_density
    custom_temperature = temperature is not None
    if custom_temperature and (rate_constants is None or transport is None or isinstance(transport, str)):
        raise ValueError('custom temperature requires explicit live rate and transport callbacks')
    if temperature is None:
        fixed_temperature = _positive(operators['temperature_K'], 'temperature')
        temperature = lambda t, z, state, p, forcing: jnp.asarray(fixed_temperature, state.dtype)
    if rate_constants is None:
        rate_constants = lambda t, z, T, state, p, forcing: p
    if isinstance(transport, str):
        if transport not in ('muscl-minmod', 'smooth_upwind2'):
            raise ValueError('unknown isothermal transport choice: ' + transport)
        transport = _native_transport(
            bed, grid, operators, gas, velocity, muscl=transport == 'muscl-minmod',
            smooth_upwind2=transport == 'smooth_upwind2')
    elif transport is None:
        transport = _native_transport(bed, grid, operators, gas, velocity)
    if not all(callable(f) for f in (temperature, rate_constants, transport)):
        raise TypeError('constitutive callbacks must be callable')
    size = (n - 1) * ng + n * ns
    nu = [[0. for _ in gas] for _ in steps]
    for j, step in enumerate(steps):
        if step['gas_product'] is not None:
            nu[j][gas_index[step['gas_product']]] += 1.
        if step['gas_reactant'] is not None:
            nu[j][gas_index[step['gas_reactant']]] -= 1.

    def pack(c, theta):
        c, theta = jnp.asarray(c), jnp.asarray(theta)
        if c.shape != (n - 1, ng) or theta.shape != (n, ns):
            raise ValueError('gas/coverage shapes disagree with the full state layout')
        return jnp.concatenate((c.ravel(), theta.ravel()))

    def unpack(state):
        state = jnp.asarray(state)
        if state.shape != (size,) or not jnp.issubdtype(state.dtype, jnp.floating):
            raise ValueError('full state must be a floating vector of the declared size')
        return state[:(n - 1) * ng].reshape(n - 1, ng), state[(n - 1) * ng:].reshape(n, ns)

    def node_rates(theta, activity, k):
        # Native operation order and site remainder; no exp/log flooring or clip.
        vacancy = 1. - jnp.sum(theta)
        values = []
        for step in steps:
            forward = k[step['forward_index']]
            for i, power in step['reactants'].items():
                forward = forward * theta[i] ** power
            forward = forward * vacancy ** step['rate_sites']
            if step['gas_reactant'] is not None:
                forward = forward * activity[gas_index[step['gas_reactant']]]
            net = forward
            if step['reverse_index'] is not None:
                reverse = k[step['reverse_index']]
                for i, power in step['products'].items():
                    reverse = reverse * theta[i] ** power
                reverse = reverse * vacancy ** step['sites_right']
                if step['gas_product'] is not None:
                    reverse = reverse * activity[gas_index[step['gas_product']]]
                net = forward - reverse
            values.append(net)
        rates = jnp.stack(values)
        dtheta = jnp.zeros(ns, dtype=theta.dtype)
        for j, step in enumerate(steps):
            for i, power in step['reactants'].items():
                dtheta = dtheta.at[i].add(-power * rates[j])
            for i, power in step['products'].items():
                dtheta = dtheta.at[i].add(power * rates[j])
        return dtheta / divisor, rates

    def fields(t, state, args):
        state = jnp.asarray(state)
        c, theta = unpack(state)
        p, inlet_t, inlet_c = args
        inlet_t, inlet_c = jnp.asarray(inlet_t), jnp.asarray(inlet_c)
        if (inlet_t.ndim != 1 or inlet_t.shape[0] < 2
                or inlet_c.shape != (inlet_t.shape[0], ng)):
            raise ValueError('forcing requires at least two times and matching gas columns')
        forcing = (inlet_t, inlet_c)
        inlet = jnp.stack([jnp.interp(t, inlet_t, inlet_c[:, j]) for j in range(ng)])
        full = jnp.vstack((inlet[None, :], c))
        z = jnp.linspace(0., length, n, dtype=state.dtype)
        T = jnp.asarray(temperature(t, z, state, p, forcing), dtype=state.dtype)
        if T.shape not in ((), (n,)):
            raise ValueError('temperature must be scalar or have one value per node')
        T = jnp.broadcast_to(T, (n,))
        k = jnp.asarray(rate_constants(t, z, T, state, p, forcing), dtype=state.dtype)
        if k.shape not in ((slots,), (n, slots)):
            raise ValueError('rate callback must supply every finite rate slot')
        k = jnp.broadcast_to(k, (n, slots))
        flow = transport(t, z, T, full, p, forcing)
        dc = jnp.asarray(flow['gas_rhs'], dtype=state.dtype)
        total = jnp.asarray(flow['concentration_total'], dtype=state.dtype)
        flow_valid = jnp.asarray(flow['valid'])
        if dc.shape != (n - 1, ng) or total.shape not in ((), (n,)):
            raise ValueError('transport gas_rhs/total-concentration shapes differ')
        if flow_valid.shape != () or flow_valid.dtype != jnp.dtype('bool'):
            raise ValueError('transport valid must be a scalar boolean certificate')
        total = jnp.broadcast_to(total, (n,))
        inert = jnp.asarray(flow.get('inert', total - jnp.sum(full, axis=1)), dtype=state.dtype)
        if inert.shape != (n,):
            raise ValueError('inert inventory must have one value per node')
        if activity_basis == 'mole_fraction':
            activity = full / total[:, None]
        elif activity_basis == 'partial_pressure':
            activity = full * (gas_constant * T[:, None])
        else:
            activity = full
        surface, rates = jax.vmap(node_rates)(theta, activity, k)
        dc = dc + coupling * (rates @ jnp.asarray(nu, dtype=state.dtype))[1:]
        derivative = jnp.concatenate((dc.ravel(), surface.ravel()))
        vacancy = 1. - jnp.sum(theta, axis=1)
        # Interpolation retains native endpoint clamping; callers schedule all
        # forcing breakpoints. Malformed/nonfinite tables are rejected, not fixed.
        valid = (jnp.isfinite(t) & jnp.all(jnp.isfinite(inlet_t))
                 & jnp.all(jnp.diff(inlet_t) > 0) & jnp.all(jnp.isfinite(inlet_c))
                 & jnp.all(jnp.isfinite(full)) & jnp.all(full >= 0)
                 & jnp.all(jnp.isfinite(theta)) & jnp.all(theta >= 0)
                 & jnp.all(vacancy >= 0) & jnp.all(jnp.isfinite(T)) & jnp.all(T > 0)
                 & jnp.all(jnp.isfinite(k)) & jnp.all(k >= 0)
                 & jnp.all(jnp.isfinite(total)) & jnp.all(total > 0)
                 & jnp.all(jnp.isfinite(inert)) & jnp.all(inert >= 0)
                 & jnp.all(jnp.isfinite(derivative)) & flow_valid)
        return dict(gas=full, coverages=theta, vacancies=vacancy, temperature=T,
                    rate_constants=k, rates=rates, surface_rhs=surface, gas_rhs=dc,
                    concentration_total=total, inert=inert, derivative=derivative, valid=valid)

    def rhs(t, state, args):
        return fields(t, state, args)['derivative']

    def admissible(t, state, args):
        return fields(t, state, args)['valid']

    return FullTCATModel(rhs, admissible, fields, pack, unpack, size,
                         (n - 1, ng, n, ns), gas, ads, slots,
                         'live-prescribed-or-externally-coupled' if custom_temperature
                         else 'explicit-isothermal')
