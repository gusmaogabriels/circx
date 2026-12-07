"""Mass-lumped P1 transport for the full finite-rate TCAT adapter.

The operator uses a mass-lumped linear finite element discretization
with edge stabilization. Chemistry is supplied by the full reactor model.
Geometry is static; a supplied constitutive callback is evaluated on every
call, with its temperature/parameter dependence intact. No energy equation,
state projection, chemical source, integration or global JAX setting is added.
"""
from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Integral

import jax.numpy as jnp


def _positive(value, name):
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError(name + ' must be positive and finite')
    return value


def assemble_p1(n_nodes, length_m, *, outlet='psu'):
    """Assemble the archived uniform-grid P1 geometry and lumped operators.

    The consistent element mass is h/6 [[2,1],[1,2]], advection is
    [[-1/2,1/2],[-1/2,1/2]], and stiffness is [[1,-1],[-1,1]]/h.
    Gas node zero is strongly prescribed and its mass equation eliminated.
    ``psu`` explicitly zeros the final advection row; it is a legacy model
    override, not a newly derived natural outflow condition. Diffusion keeps
    the terminal half-mass, equivalent to the archived mirrored outlet row.
    """
    import numpy as np

    if isinstance(n_nodes, bool) or not isinstance(n_nodes, Integral) or n_nodes < 3:
        raise ValueError('n_nodes must be a static integer >=3')
    length_m = _positive(length_m, 'bed length')
    if outlet not in ('psu', 'convective'):
        raise ValueError('outlet must be psu or convective')
    h = length_m / (n_nodes - 1)
    M = np.zeros((n_nodes, n_nodes), dtype=float)
    C = np.zeros_like(M)
    K = np.zeros_like(M)
    for e in range(n_nodes - 1):
        q = np.ix_([e, e + 1], [e, e + 1])
        M[q] += h / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
        C[q] += np.array([[-0.5, 0.5], [-0.5, 0.5]])
        K[q] += np.array([[1.0, -1.0], [-1.0, 1.0]]) / h
    mass = M.sum(axis=1)
    gradient_full = C / mass[:, None]
    gradient = gradient_full[1:].copy()
    if outlet == 'psu':
        gradient[-1] = 0.0
    return dict(h=h, consistent_mass=M, mass=mass, advection_weak=C,
                stiffness=K, gradient=gradient, gradient_full=gradient_full,
                laplacian=(-K / mass[:, None])[1:], outlet=outlet)


def build_fe_transport(bed, grid, operators, *, constitutive=None,
                       velocity='psu-variable', stabilization='minimal-edge',
                       outlet=None):
    """Return ``transport(t,z,T,gas,p,forcing)`` for ``build_full_model``.

    ``gas`` includes the prescribed inlet and has shape (nodes,gases).
    The callback returns transport only; ``tcat_full`` owns all gas/surface
    chemistry, site-density/load conversion, coverages and activity conversion.
    Static inputs are bed length/porosity, node count, outlet and ordered gas
    species/injector identity. The inherited ``grid.convection`` is not used:
    selecting this factory explicitly selects the P1 operator instead.

    With ``constitutive=None``, the operator metadata explicitly specifies a
    fixed isothermal flow: dispersion, superficial_velocity, concentration_total,
    injector_fraction, inert_feed_fraction and temperature_K. Temperature changes
    then make ``valid`` false; fixed coefficients are not silently advertised as
    temperature/parameter dependent.

    A live ``constitutive(t,z,T,gas,p,forcing)`` must return a mapping containing:

    * dispersion: (gases,), nonnegative physical axial dispersion;
    * superficial_velocity: scalar, nonnegative inlet superficial speed;
    * concentration_total: positive scalar, spatially uniform gas concentration;
    * injector_fraction, inert_feed_fraction: scalars in (0,1];
    * valid: scalar boolean certifying the caller's constitutive assumptions.

    Every value is read anew inside each call; nothing derived from p/T/state is
    converted to Python or cached. These scalar/uniform coefficients deliberately
    retain the original split-product PSU velocity law. Spatially varying total
    concentration/dispersion, additional expansion terms, or an energy balance
    require a separately declared model; supplying T alone does not provide one.
    The caller owns the physical consistency of any live constitutive law.

    Physical diffusion and artificial stabilization are returned separately.
    The latter is max(0,h*max(abs(u_left),abs(u_right))/(2*epsilon)-D_species).
    This max is piecewise differentiable. No smooth surrogate, floor or accepted
    state clip is introduced; ``valid`` reports a domain failure without repair.
    """
    if velocity not in ('frozen', 'psu-variable'):
        raise ValueError('velocity must be frozen or psu-variable')
    if stabilization not in ('none', 'minimal-edge'):
        raise ValueError('stabilization must be none or minimal-edge')
    species = tuple(operators['species'])
    if not species or len(set(species)) != len(species):
        raise ValueError('nonempty uniquely ordered gas species required')
    injector = operators['injector_species']
    if injector is not None and injector not in species:
        raise ValueError('injector species is absent')
    outlet = grid.outlet if outlet is None else outlet
    geometry = assemble_p1(grid.n_nodes, bed.length_m, outlet=outlet)
    n, ng, h = grid.n_nodes, len(species), geometry['h']
    void = _positive(bed.void_fraction, 'void fraction')
    if void >= 1. or float(operators['void_fraction']) != void:
        raise ValueError('bed/operator void fractions must match and lie in (0,1)')
    # Only immutable geometry is captured; convert to the live gas dtype below.
    L = tuple(tuple(float(v) for v in row) for row in geometry['laplacian'])
    G = tuple(tuple(float(v) for v in row) for row in geometry['gradient'])
    mass = tuple(float(v) for v in geometry['mass'])
    injected = tuple(name == injector for name in species)
    if constitutive is None:
        dispersion = tuple(float(v) for v in operators['dispersion'])
        speed = float(operators['superficial_velocity'])
        total = _positive(operators['concentration_total'], 'total concentration')
        fraction = float(operators['injector_fraction'])
        feed = float(operators['inert_feed_fraction'])
        fixed_T = _positive(operators['temperature_K'], 'temperature')
        if len(dispersion) != ng or any(not isfinite(v) or v < 0 for v in dispersion):
            raise ValueError('one finite nonnegative dispersion per gas required')
        if not isfinite(speed) or speed < 0 or not (0 < fraction <= 1 and 0 < feed <= 1):
            raise ValueError('invalid fixed speed or feed/injector fractions')

        def constitutive(t, z, T, gas, p, forcing):
            del t, z, p, forcing
            return dict(dispersion=dispersion, superficial_velocity=speed,
                        concentration_total=total, injector_fraction=fraction,
                        inert_feed_fraction=feed,
                        valid=jnp.all(jnp.asarray(T, gas.dtype) == fixed_T))
    elif not callable(constitutive):
        raise TypeError('constitutive must be callable or None')

    def transport(t, z, T, gas, p, forcing):
        gas = jnp.asarray(gas)
        if gas.shape != (n, ng) or not jnp.issubdtype(gas.dtype, jnp.floating):
            raise ValueError('gas must be floating with shape (nodes,gases)')
        values = constitutive(t, z, T, gas, p, forcing)
        if not isinstance(values, Mapping):
            raise TypeError('constitutive callback must return a mapping')
        D, us0, total, fraction, feed = (jnp.asarray(values[key], dtype=gas.dtype)
            for key in ('dispersion', 'superficial_velocity', 'concentration_total',
                        'injector_fraction', 'inert_feed_fraction'))
        valid = jnp.asarray(values['valid'])
        if D.shape != (ng,) or any(x.shape != () for x in (us0, total, fraction, feed)):
            raise ValueError('dispersion must be (gases,); other FE coefficients must be scalar')
        if valid.shape != () or valid.dtype != jnp.dtype('bool'):
            raise ValueError('constitutive valid must be a scalar boolean')
        weight = jnp.where(jnp.asarray(injected), 1. / fraction, 1.)
        non_inert = gas @ weight
        inert = total - non_inert
        u = (us0 * total * feed / inert if velocity == 'psu-variable'
             else jnp.full((n,), us0, dtype=gas.dtype))
        gradient = jnp.asarray(G, dtype=gas.dtype)
        diffusion = (jnp.asarray(L, dtype=gas.dtype) @ gas) * D[None, :]
        convection = -(u[1:] / void)[:, None] * (gradient @ gas)
        expansion = jnp.zeros_like(convection)
        if velocity == 'psu-variable':
            expansion = -(gas[1:] / void) * (u[1:] / inert[1:] * (gradient @ non_inert))[:, None]
        if stabilization == 'minimal-edge':
            edge_speed = jnp.maximum(jnp.abs(u[:-1]), jnp.abs(u[1:])) / void
            artificial = jnp.maximum(0., .5 * h * edge_speed[:, None] - D[None, :])
        else:
            artificial = jnp.zeros((n - 1, ng), dtype=gas.dtype)
        flux = artificial * (gas[1:] - gas[:-1]) / h
        stabilized = jnp.concatenate((flux[1:] - flux[:-1], -flux[-1:]), axis=0)
        stabilized = stabilized / jnp.asarray(mass, dtype=gas.dtype)[1:, None]
        if outlet == 'psu':
            stabilized = stabilized.at[-1].set(0.)
        dc = diffusion + convection + expansion + stabilized
        valid = (valid & jnp.all(jnp.isfinite(D)) & jnp.all(D >= 0)
                 & jnp.isfinite(us0) & (us0 >= 0) & jnp.isfinite(total) & (total > 0)
                 & jnp.isfinite(fraction) & (fraction > 0) & (fraction <= 1)
                 & jnp.isfinite(feed) & (feed > 0) & (feed <= 1)
                 & jnp.all(jnp.isfinite(gas)) & jnp.all(jnp.isfinite(inert))
                 & jnp.all(inert > 0 if velocity == 'psu-variable' else inert >= 0)
                 & jnp.all(jnp.isfinite(dc)))
        return dict(gas_rhs=dc, concentration_total=total, inert=inert, valid=valid,
                    diffusion=diffusion, convection=convection, expansion=expansion,
                    stabilization=stabilized, artificial_diffusion=artificial,
                    physical_dispersion=D, superficial_velocity=u)

    return transport
