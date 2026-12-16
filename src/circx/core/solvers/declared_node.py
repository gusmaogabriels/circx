"""Experimental declared-equilibrium reaction node with checked implicit updates.

This is a fixed set of declared equilibrium rows, not all-surface PSSH, an
automatic reduction, an active-set solver, or an upstream implementation change.
The primal uses canonical feasible_root, whose canonical implicit_root rule
differentiates the exact augmented residual on a regular accepted branch.
"""
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp

from circx.core.solvers.feasible_root import feasible_root


class DeclaredNode(NamedTuple):
    step: object
    residual: object


def build_declared_node(*, kinetic_rates, constraints, admissible,
                        gas_kinetic, surface_kinetic,
                        gas_equilibrium, surface_equilibrium,
                        residual_bounds, gas_mode, initialization,
                        gas_source=None, conservation_gas=None,
                        conservation_surface=None, iterations=40,
                        state_scales=None, row_scales=None):
    """Build a flat-state implicit map with unknown ``z=[C,theta,xi]``.

    Callbacks ``kinetic_rates(C,theta,p)``, ``constraints(C,theta,p)`` and
    ``admissible(C,theta,p)`` return respectively nK native rates, nE declared
    algebraic rows and one Boolean. They own the activity/parameter transforms,
    vacancy/site reconstruction and domain, with every physical dependency live.
    Rates and constraints must allow evaluation at rejected trial points without
    Python exceptions. The solver does not clip states, rates or forcing.

    Stoichiometry columns are ordered kinetic, then equilibrium. ``xi`` is an
    integrated equilibrium extent per site, unrestricted in sign. No fast rate
    is obtained by subtracting large forward/reverse kinetic rates on g=0.
    Bounds have length nGas+nSurface+nE, in the raw gas/surface/constraint-row
    units. They are fixed positive absolute residual bounds, not error estimates.

    ``step(C0,theta0,p,dt,beta,rate_divisor,seed=None)`` uses live scalar dt>=0,
    beta>0 and rate_divisor>0. Native kinetic rates divided by rate_divisor have
    site-turnover/time units. For per-site rates, rate_divisor=1; for native
    mol/(kg-catalyst*s), rate_divisor=Ct in mol-sites/kg-catalyst. With C in
    mol/m^3-gas, beta=rho_bulk*Ct/epsilon in mol-sites/m^3-gas. Thus BOTH kinetic
    and equilibrium extents enter gas inventory through beta exactly once.

    ``gas_mode='finite'`` imposes C-C0-dt*gas_source-beta*gas_extent=0 and g at
    the same endpoint. Optional gas_source(C,theta,p) is a concentration/time
    source (e.g. transport); this is a coupled BE operator, not a Strang split.
    ``'prescribed'`` instead imposes C=C0 and refuses gas_source. Gas production
    is still reconstructed. ``gas_if_inventory_updated`` names the separate
    explicit inventory update; its constraint defect is reported separately and
    is NOT asserted zero. Node0 reservoir exchange can use ``gas_increment``.

    ``initialization='preserve'`` retains supplied C0/theta0 in balance rows,
    including initially inconsistent g, and resolves it in the requested map.
    ``'require_consistent'`` rejects supplied initial g beyond its row bounds.
    Neither silently projects. A separate explicit call with dt=0 and preserve
    solves the conservative fast projection in finite mode (reservoir projection
    in prescribed mode), and its differentiated result can seed the next call.
    Integrated extents remain defined at dt=0; this API never divides xi by dt.

    Optional state_scales and row_scales are fixed positive references in
    [C, theta, xi] and [gas, surface, constraint] order. Supply both to
    change Newton coordinates. The physical inputs, outputs, residual bounds
    and conservation checks retain their original units.

    Optional conservation row matrices must satisfy Lg*G+Ls*S=0 exactly in the
    supplied representation. The certificate reports actual inventory/surface
    change, subtracting the finite gas_source contribution; prescribed mode uses
    reconstructed reaction gas exchange. These diagnostics are not conditioning,
    root uniqueness, temporal accuracy or gradient-accuracy certificates.
    """
    if (state_scales is None) != (row_scales is None):
        raise ValueError("supply both state_scales and row_scales or neither")
    if gas_mode not in ('finite', 'prescribed'):
        raise ValueError("gas_mode must be 'finite' or 'prescribed'")
    if initialization not in ('preserve', 'require_consistent'):
        raise ValueError("initialization must be 'preserve' or 'require_consistent'")
    if gas_mode == 'prescribed' and gas_source is not None:
        raise ValueError('gas_source is supported only by the finite-gas operator')
    for name,callback in (('kinetic_rates',kinetic_rates),('constraints',constraints),
                          ('admissible',admissible)):
        if not callable(callback):raise TypeError(name+' must be callable')
    if gas_source is not None and not callable(gas_source):
        raise TypeError('gas_source must be callable or None')
    if isinstance(iterations,bool) or not isinstance(iterations,Integral) or iterations<0:
        raise ValueError('iterations must be a nonnegative static integer')
    matrices=tuple(jnp.asarray(x) for x in
        (gas_kinetic,surface_kinetic,gas_equilibrium,surface_equilibrium))
    if any(x.ndim!=2 for x in matrices):raise ValueError('stoichiometry must be rank two')
    if any(jnp.issubdtype(x.dtype,jnp.complexfloating) for x in matrices):
        raise TypeError('real stoichiometry required')
    Gk,Sk,Ge,Se=matrices
    ng,nk=Gk.shape;ns,ne=Se.shape
    if ng<1 or ns<1 or ne<0 or (ne==0 and nk<1) or Sk.shape!=(ns,nk) or Ge.shape!=(ng,ne):
        raise ValueError('incompatible gas/surface/kinetic/equilibrium dimensions')
    size=ng+ns+ne
    bounds=jnp.asarray(residual_bounds)
    if bounds.shape!=(size,):raise ValueError('residual_bounds must match the flat residual')
    if jnp.issubdtype(bounds.dtype,jnp.complexfloating):raise TypeError('real bounds required')
    if (conservation_gas is None)!=(conservation_surface is None):
        raise ValueError('supply both conservation matrices or neither')
    if conservation_gas is None:
        Lg,Ls=jnp.zeros((0,ng)),jnp.zeros((0,ns))
    else:
        Lg,Ls=jnp.asarray(conservation_gas),jnp.asarray(conservation_surface)
        if Lg.ndim!=2 or Ls.ndim!=2 or Lg.shape[1]!=ng or Ls.shape!=(Lg.shape[0],ns):
            raise ValueError('incompatible conservation row dimensions')
        if any(jnp.issubdtype(x.dtype,jnp.complexfloating) for x in (Lg,Ls)):
            raise TypeError('real conservation rows required')

    def vector(value,n,name,dtype):
        value=jnp.asarray(value)
        if jnp.issubdtype(value.dtype,jnp.complexfloating):
            raise TypeError(name+' must be real')
        if value.shape!=(n,):raise ValueError(name+' has an incompatible shape')
        return value.astype(dtype)

    def unpack(z):
        return z[:ng],z[ng:ng+ns],z[ng+ns:]

    def rates(C,theta,p):
        return vector(kinetic_rates(C,theta,p),nk,'kinetic_rates',C.dtype)

    def equations(C,theta,p):
        return vector(constraints(C,theta,p),ne,'constraints',C.dtype)

    def source(C,theta,p):
        return (jnp.zeros_like(C) if gas_source is None else
                vector(gas_source(C,theta,p),ng,'gas_source',C.dtype))

    def domain(C,theta,p):
        value=jnp.asarray(admissible(C,theta,p))
        if value.shape!=() or value.dtype!=jnp.bool_:
            raise ValueError('admissible must return one Boolean')
        return value

    def residual(z,C0,theta0,p,dt,beta,rate_divisor):
        C,theta,xi=unpack(z)
        gk,sk,ge,se=(x.astype(C.dtype) for x in matrices)
        kinetic_extent=dt*(rates(C,theta,p)/rate_divisor)
        surface_row=theta-theta0-sk@kinetic_extent-se@xi
        if gas_mode=='finite':
            gas_row=C-C0-dt*source(C,theta,p)-beta*(gk@kinetic_extent+ge@xi)
        else:
            gas_row=C-C0
        return jnp.concatenate((gas_row,surface_row,equations(C,theta,p)))

    def step(C0,theta0,p,dt,beta,rate_divisor,*,seed=None):
        C0,theta0=jnp.asarray(C0),jnp.asarray(theta0)
        dtype=jnp.result_type(C0,theta0,dt,beta,rate_divisor,0.)
        if not jnp.issubdtype(dtype,jnp.floating):raise TypeError('real floating states required')
        C0=vector(C0,ng,'C0',dtype);theta0=vector(theta0,ns,'theta0',dtype)
        dt,beta,rate_divisor=(jnp.asarray(x,dtype=dtype) for x in (dt,beta,rate_divisor))
        if any(x.shape!=() for x in (dt,beta,rate_divisor)):
            raise ValueError('dt, beta and rate_divisor must be scalars')
        initial=jnp.concatenate((C0,theta0,jnp.zeros((ne,),dtype=dtype))) if seed is None else vector(seed,size,'seed',dtype)
        scales=jnp.asarray(bounds,dtype=dtype)
        initial_constraint=equations(C0,theta0,p)
        stoichiometry_defect=jnp.concatenate((Lg@Gk+Ls@Sk,Lg@Ge+Ls@Se),axis=1)
        input_valid=(jnp.all(jnp.isfinite(C0)) & jnp.all(jnp.isfinite(theta0))
            & jnp.isfinite(dt) & (dt>=0) & jnp.isfinite(beta) & (beta>0)
            & jnp.isfinite(rate_divisor) & (rate_divisor>0)
            & jnp.all(jnp.isfinite(scales)) & jnp.all(scales>0)
            & jnp.all(jnp.isfinite(initial_constraint)) & domain(C0,theta0,p)
            & jnp.all(jnp.isfinite(stoichiometry_defect))
            & jnp.all(stoichiometry_defect==0))
        for matrix in matrices:
            input_valid=input_valid & jnp.all(jnp.isfinite(matrix))
        if initialization=='require_consistent' and ne>0:
            input_valid=input_valid & jnp.all(jnp.abs(initial_constraint)<=scales[-ne:])
        equation=lambda z:residual(z,C0,theta0,p,dt,beta,rate_divisor)
        feasible=lambda z:input_valid & jnp.all(jnp.isfinite(z)) & domain(*unpack(z)[:2],p)
        if state_scales is None:
            root=feasible_root(equation,initial,scales,feasible,iterations=int(iterations))
        else:
            from .scaled_root import scaled_feasible_root
            root = scaled_feasible_root(
                equation, initial, scales, feasible, state_scales=state_scales,
                row_scales=row_scales, iterations=int(iterations))

        C,theta,xi=unpack(root)
        raw=equation(root);scaled=raw/scales
        is_admissible=domain(C,theta,p)
        valid=(input_valid & jnp.all(jnp.isfinite(root)) & is_admissible
            & jnp.all(jnp.isfinite(raw)) & jnp.all(jnp.abs(raw)<=scales))
        kinetic_extent=dt*(rates(C,theta,p)/rate_divisor)
        gas_increment=beta*(Gk.astype(dtype)@kinetic_extent+Ge.astype(dtype)@xi)
        gas_source_increment=dt*source(C,theta,p)
        inventory=C0+gas_source_increment+gas_increment
        inventory_constraint=equations(inventory,theta,p)
        reaction_gas_change=((C-C0-gas_source_increment)/beta if gas_mode=='finite'
                             else gas_increment/beta)
        conservation_defect=Lg.astype(dtype)@reaction_gas_change+Ls.astype(dtype)@(theta-theta0)
        # All scientific outputs reject together. Diagnostic input rows may
        # remain finite on failure and never substitute for the root verdict.
        factor=jax.lax.stop_gradient(jnp.where(valid,jnp.asarray(1.,dtype),jnp.asarray(jnp.nan,dtype)))
        return dict(root=root*factor,gas=C*factor,surface=theta*factor,
            equilibrium_extent=xi*factor,kinetic_extent=kinetic_extent*factor,
            gas_increment=gas_increment*factor,gas_source_increment=gas_source_increment*factor,
            gas_if_inventory_updated=inventory*factor,
            constraint_at_inventory_update=inventory_constraint*factor,
            certificate=dict(raw_residual=raw,scaled_residual=scaled,
                initial_constraint=initial_constraint,valid=valid,input_valid=input_valid,
                admissible=is_admissible,conservation_defect=conservation_defect,
                stoichiometry_defect=stoichiometry_defect,
                inventory_admissible=domain(inventory,theta,p),
                inventory_constraint_finite=jnp.all(jnp.isfinite(inventory_constraint))))

    return DeclaredNode(step=step,residual=residual)
