"""Experimental TCAT axial-call adapter for declared mass-action mechanisms.

Supported surface dissociations use limited transport and finite interior gas
inventories. Other declarations retain the prescribed-gas CN split. An explicit
denominator-QSS mode supports ordinary rational kinetic rows without QE;
separate lump and vanish routes use declared logarithmic coordinates. The input
is TCAT's already parsed Mechanism; callers still own physical parameter and
derived-slot construction. No upstream module or file is replaced.
"""
from copy import deepcopy
from fractions import Fraction
from math import ceil, frexp, isfinite, ldexp
from numbers import Integral, Real

import jax
import jax.numpy as jnp

from circx.core.integration.transport import HIGHER_SCHEMES
from circx.core.solvers.declared_node import build_declared_node


def _rank(rows):
    """Exact rank of small static integer/rational mechanism matrices."""
    a = [[Fraction(x) for x in row] for row in rows]
    rank = 0
    for col in range(len(a[0]) if a else 0):
        pivot = next((i for i in range(rank, len(a)) if a[i][col]), None)
        if pivot is None:
            continue
        a[rank], a[pivot] = a[pivot], a[rank]
        divisor = a[rank][col]
        a[rank] = [v / divisor for v in a[rank]]
        for i in range(rank + 1, len(a)):
            factor = a[i][col]
            a[i] = [v - factor * p for v, p in zip(a[i], a[rank])]
        rank += 1
    return rank


def _structure(mech, *, finite=False):
    """Validate the parsed declaration before reading any numerical slot."""
    gas, ads = tuple(mech.gas), tuple(mech.adsorbates)
    steps = deepcopy(tuple(mech.steps))
    ng, ns, slots = len(gas), len(ads), mech.n_slots
    if not ng or not ns or len(set(gas)) != ng or len(set(ads)) != ns:
        raise ValueError('nonempty, uniquely ordered gas and adsorbate names required')
    if isinstance(slots, bool) or not isinstance(slots, Integral) or slots < 1:
        raise ValueError('n_slots must include every free and derived constant')
    if getattr(mech, 'quasi_steady', ()):
        raise NotImplementedError('qss/vanished scaled coordinates are not supported')
    gas_index = {name: i for i, name in enumerate(gas)}
    kinetic, equilibrium = [], []

    def slot(value, name):
        if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < slots:
            raise ValueError(name + ' must identify a live packed constant slot')

    for position, step in enumerate(steps):
        if step.get('forward_unit', False) or step.get('reverse_unit', False):
            raise NotImplementedError('quasi-steady reference terms are not supported')
        if step['denominator'] is not None or step['rate_sites'] != step['sites_left']:
            raise NotImplementedError('rational/lumped rate laws are not supported')
        for name in ('sites_left', 'sites_right', 'rate_sites'):
            value = step[name]
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError('nonnegative integer vacancy exponents required')
        for side in ('reactants', 'products'):
            for index, power in step[side].items():
                if (isinstance(index, bool) or not isinstance(index, Integral)
                        or not 0 <= index < ns or isinstance(power, bool)
                        or not isinstance(power, Integral) or power < 0):
                    raise ValueError('adsorbate factors require valid indices and integer powers')
        for side in ('gas_reactant', 'gas_product'):
            if step[side] is not None and step[side] not in gas_index:
                raise ValueError('reaction names an absent gas species')
        declaration = step['constraint']
        kind = None if declaration is None else declaration['kind']
        if kind not in (None, 'equilibrated', 'thermodynamic_closure'):
            raise NotImplementedError('unsupported declared reaction constraint: ' + str(kind))
        is_qe = kind == 'equilibrated' or (
            kind == 'thermodynamic_closure' and declaration.get('equilibrated', False))
        if is_qe:
            if (not step['reversible'] or step['forward_index'] is not None
                    or step['reverse_index'] is not None):
                raise ValueError('QE needs a reversible declaration and an equilibrium slot only')
            slot(step['equilibrium_index'], 'equilibrium_index')
            equilibrium.append(position)
        else:
            if step['equilibrium_index'] is not None:
                raise ValueError('equilibrium slot has no supported declaration')
            slot(step['forward_index'], 'forward_index')
            if step['reversible']:
                slot(step['reverse_index'], 'reverse_index')
            elif step['reverse_index'] is not None or kind is not None:
                raise ValueError('irreversible kinetic step cannot have reverse/closure slots')
            kinetic.append(position)
    if finite:
        if getattr(mech, 'multisite', None) is not None:
            raise ValueError('finite chemistry requires a single site type')
        if equilibrium or not kinetic:
            raise ValueError('finite chemistry requires kinetic steps and no QE rows')
        if any(s['gas_reactant'] is not None and s['gas_product'] is not None for s in steps):
            raise ValueError('finite inventory requires diagonal gas exchange')
    elif not equilibrium:
        raise ValueError('this adapter requires at least one declared QE row; use the kinetic compiler otherwise')
    if tuple(mech.equilibrated_steps) != tuple(equilibrium):
        raise ValueError('parsed equilibrium positions disagree with declarations')

    def stoichiometry(positions):
        G = [[0 for _ in positions] for _ in gas]
        S = [[0 for _ in positions] for _ in ads]
        for col, position in enumerate(positions):
            step = steps[position]
            for name, sign in (('gas_reactant', -1), ('gas_product', 1)):
                if step[name] is not None:
                    G[gas_index[step[name]]][col] += sign
            for side, sign in (('reactants', -1), ('products', 1)):
                for index, power in step[side].items():
                    S[index][col] += sign * power
        return G, S

    Gk, Sk = stoichiometry(kinetic)
    Ge, Se = stoichiometry(equilibrium)
    ne = len(equilibrium)
    if _rank(Se) != ne:
        raise ValueError('dependent surface QE stoichiometry leaves extents undetermined')

    def clean_gradient(step, side, sites):
        # Derivative at theta=0, vacancy=1, all gas activities=1. This is the
        # same structural startup test as TCAT's unit-K clean-surface Schur
        # check, evaluated exactly without importing its numerical compiler.
        powers = step[side]
        degree = sum(powers.values())
        if degree == 0:
            return [-step[sites] for _ in ads]
        return [int(degree == 1 and powers.get(i, 0) == 1) for i in range(ns)]

    gradients = []
    for position in equilibrium:
        s = steps[position]
        left = clean_gradient(s, 'reactants', 'sites_left')
        right = clean_gradient(s, 'products', 'sites_right')
        gradients.append([Fraction(a - b, 2) for a, b in zip(left, right)])
    schur = [[sum(row[i] * Se[i][j] for i in range(ns)) for j in range(ne)]
             for row in gradients]
    if _rank(schur) != ne:
        raise ValueError('declared QE rows are singular at the unit-K clean-surface startup check')
    return gas, ads, steps, kinetic, equilibrium, (Gk, Sk, Ge, Se), int(slots)


def compile_axial_integrator(mech, bed, grid, operators, velocity='psu-variable',
                             rate_basis='per-catalyst-mass', *,
                             residual_atol=1e-10, iterations=40,
                             chemistry='equilibrium', node_factory=None, scheme='auto',
                             transport_substeps=None, startup_refinement=None,
                             startup_seed=False, transport_target=.85,
                             rate_precision='standard', log_speed_steps=(),
                             quadratic_retry=False, rate_rtol=None,
                             inventory_stencil=None):
    """Return TCAT-compatible ``integrate`` and ``outlet`` functions.

    All four numerical call inputs remain live: ``k`` is the fully packed
    free+derived rate/K vector; ``inlet`` is concentration in mech.gas order;
    theta0 is (nodes, adsorbates), c0 is (nodes-1, gases). Both trajectory forms
    include the supplied initial row. Node0 carries catalyst but is a gas
    reservoir, so its computed exchange is not an inventory update.

    Use chemistry='finite' for a fully kinetic mass-action declaration with
    diagonal gas exchange. This requires the inventory path and an empty QE
    set. All forward and reverse slots remain live, including derived slots.

    In x64, high turnover can select coupled two-word reaction extents
    before either inlet or interior is solved. The reaction_step diagnostic
    state_low is the low word in gas then surface order. The raw certificate
    refers to the pair. Transport and saved fields use the exported word.

    inventory_stencil selects an explicit high-resolution reconstruction
    for an upwind2 grid supplied by TCAT. Only inventory transport supports
    this override. The resolved name is recorded in integrate.contract.

    With finite chemistry, rate_precision='guarded' evaluates mass-action
    products and net rates using compensated float64 arithmetic. Optionally
    give log_speed_steps as a tuple of zero-based reversible step positions.
    Append one signed log multiplier per selected step to k, in that order.
    The multiplier acts on the whole net rate and preserves its equilibrium
    constant. Supply base constants without that multiplier.
    'adaptive' uses a per-reaction roundoff screen with rate_rtol (1e-10
    by default). The switch is held fixed in differentiation. The returned
    integrate.rate_mask(C, theta, k) reports the decisions at a single cell.
    For finite chemistry, quadratic_retry=True allows an additional surface
    proposal after failed continuation. The original coupled residual and
    domain checks still decide acceptance.

    The default chooses limited RK2 transport and finite gas exchange for
    a single surface dissociation with diagonal gas exchange, mirrored outlet
    and dispersion data. Request scheme='inventory' to require this path.
    Set transport_substeps to fix the number of RK2 steps per half interval.
    With automatic subdivisions transport_target sets the nominal load
    per RK2 step. The actual stage guard remains unchanged. For fully kinetic
    empty beds startup_seed=True retries failed interior root proposals
    using a half interval solely as a guess for the original equations.
    For inventory schemes startup_refinement=(intervals, subdivisions)
    resolves the first intervals on a fixed finer clock. Inlet values are
    interpolated linearly. All substeps must pass the physical checks.
    Returned samples stay on the original grid.
    A custom node or unsupported structure retains the prescribed-gas split
    with supplied CN operators. Request scheme='cn' to force that split.

    Startup preserves the supplied state. The first BE reaction step resolves
    inconsistent initial QE without a preprojection. Acceptance and implicit
    derivatives use the original physical equations. Invalid roots or fields
    reject the entire trajectory with NaNs and an infinite residual. Refine
    time and space separately to assess trajectory and gradient accuracy.
    """
    if not isinstance(quadratic_retry, bool) or (quadratic_retry and chemistry != 'finite'):
        raise ValueError("quadratic_retry is a boolean option for finite chemistry")
    if rate_precision not in ('standard', 'guarded', 'adaptive'):
        raise ValueError("rate_precision must be 'standard', 'guarded' or 'adaptive'")
    if rate_precision != 'standard' and (chemistry != 'finite' or not jax.config.x64_enabled):
        raise ValueError("guarded rates require finite chemistry and JAX_ENABLE_X64=1")
    if rate_precision == 'adaptive':
        if rate_rtol is None:
            rate_rtol = 1.e-10
        if (isinstance(rate_rtol, bool) or not isinstance(rate_rtol, Real)
                or not isfinite(rate_rtol) or not 0 < rate_rtol < 1):
            raise ValueError('rate_rtol must be a finite scalar between zero and one')
        rate_rtol = float(rate_rtol)
    elif rate_rtol is not None:
        raise ValueError('rate_rtol requires adaptive precision')
    if not isinstance(log_speed_steps, tuple) or any(
            isinstance(i, bool) or not isinstance(i, Integral) for i in log_speed_steps):
        raise ValueError('log_speed_steps must be a tuple of integer step positions')
    if log_speed_steps and rate_precision == 'standard':
        raise ValueError('log_speed_steps requires guarded or adaptive rates')
    if chemistry not in ('finite', 'equilibrium', 'denominator-qss', 'lump', 'vanish'):
        raise ValueError('unknown declared chemistry mode: ' + str(chemistry))
    scaled = None
    qss_program = None
    if chemistry in ('lump', 'vanish'):
        from circx.mkm.reactors.tcat_scaled import build_scaled_node, scaled_declaration
        if node_factory is not None:
            raise ValueError('a scaled reduction supplies its own augmented node')
        if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 0:
            raise ValueError('iterations must be a nonnegative integer')
        mech = deepcopy(mech)
        scaled = scaled_declaration(mech, chemistry)
        gas, ads, steps = tuple(mech.gas), tuple(mech.adsorbates), mech.steps
        kinetic, equilibrium, slots = list(range(len(steps))), [], mech.n_slots
        matrices = scaled[:2] + ([[] for _ in gas], [[] for _ in ads])
    elif chemistry == 'denominator-qss':
        from circx.mkm.qss_rates import compile_qss_rates
        qss_program = compile_qss_rates(mech)
        description = qss_program.description
        gas, ads, steps = tuple(mech.gas), tuple(mech.adsorbates), deepcopy(tuple(mech.steps))
        kinetic, equilibrium, slots = list(range(len(steps))), [], description['n_slots']
        matrices = (description['gas_stoichiometry'], description['surface_stoichiometry'],
                    [[] for _ in gas], [[] for _ in ads])
    else:
        gas, ads, steps, kinetic, equilibrium, matrices, slots = _structure(mech, finite=chemistry == 'finite')
    if log_speed_steps and (len(set(log_speed_steps)) != len(log_speed_steps)
                            or any(i < 0 or i >= len(steps) or not steps[i]['reversible']
                                   for i in log_speed_steps)):
        raise ValueError('log_speed_steps must name distinct reversible steps')
    ng, ns, ne = len(gas), len(ads), len(equilibrium)
    n = grid.n_nodes
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 3:
        raise ValueError('grid.n_nodes must be a static integer >=3')
    if velocity not in ('psu-variable', 'frozen'):
        raise ValueError('unsupported velocity mode')
    if rate_basis not in ('per-catalyst-mass', 'per-site'):
        raise ValueError('unsupported rate_basis')
    convection = grid.convection
    if inventory_stencil is not None:
        if convection != 'upwind2' or inventory_stencil not in HIGHER_SCHEMES:
            raise ValueError('inventory_stencil requires an upwind2 grid and a supported reconstruction')
        convection = inventory_stencil
    if convection not in ('upwind2', 'upwind1', 'centred', 'muscl', *HIGHER_SCHEMES) or grid.outlet not in ('psu', 'convective'):
        raise ValueError('unsupported transport declaration')
    if convection == 'oweno3' and n < 4:
        raise ValueError('oweno3 needs at least four nodes including the inlet')
    if convection == 'weno5z' and n < 5:
        raise ValueError('weno5z needs at least five nodes including the inlet')
    if tuple(operators['species']) != gas:
        raise ValueError('operators species order must equal mech.gas')
    scalar_names = ('dt', 'concentration_total', 'temperature_K', 'void_fraction')
    if any(not isfinite(float(operators[key])) or float(operators[key]) <= 0 for key in scalar_names):
        raise ValueError('positive finite time, concentration, temperature and void fraction required')
    if not isfinite(float(residual_atol)) or residual_atol <= 0:
        raise ValueError('residual_atol must be positive and finite')
    if operators['void_fraction'] != bed.void_fraction or not 0 < bed.void_fraction < 1:
        raise ValueError('bed/operator void fractions must agree in (0,1)')
    Ct, rho = bed.site_density_mol_per_kg, bed.bulk_density_kg_per_m3
    if not all(isfinite(float(v)) and v > 0 for v in (Ct, rho, bed.length_m)):
        raise ValueError('positive finite site density, bulk density and bed length required')
    dt, total = operators['dt'], operators['concentration_total']
    beta = rho * Ct / bed.void_fraction
    divisor = Ct if rate_basis == 'per-catalyst-mass' else 1.0
    P, q = jnp.asarray(operators['P_half']), jnp.asarray(operators['q_half'])
    G = jnp.asarray(operators['gradient'])
    if P.shape != (ng, n-1, n-1) or q.shape != (ng, n-1) or G.shape != (n-1, n):
        raise ValueError('transport matrix shapes disagree with the declared grid/species')
    if any(jnp.issubdtype(a.dtype, jnp.complexfloating) for a in (P, q, G)):
        raise TypeError('transport operators must be real')
    from ._dissociation import _free_sites, _within_sites, build_dissociation_node, dissociation
    pivot = dissociation(steps, equilibrium) if node_factory is None else None
    kinetic_only = chemistry == 'finite'
    eligible = ((pivot is not None or kinetic_only) and grid.outlet == 'psu'
                and 'dispersion' in operators)
    if kinetic_only and (node_factory is not None or scheme == 'cn' or not eligible):
        raise ValueError('finite chemistry requires built-in inventory, mirrored outlet and dispersion')
    if scheme not in ('auto', 'inventory', 'cn'):
        raise ValueError('unknown integration scheme')
    if scheme == 'inventory' and not eligible:
        raise ValueError('inventory requires dissociation, mirrored outlet and dispersion')
    inventory = eligible and scheme != 'cn'
    if convection in ('muscl', *HIGHER_SCHEMES) and not inventory:
        raise ValueError(f"{convection} requires the inventory transport scheme")
    if not isinstance(startup_seed, bool) or (startup_seed and not kinetic_only):
        raise ValueError('startup_seed is a boolean option for finite chemistry')
    if not 0 < transport_target <= .85 or (transport_target != .85 and
            (not inventory or transport_substeps is not None)):
        raise ValueError('transport_target requires automatic inventory steps and 0 < target <= 0.85')
    if startup_refinement is not None:
        if (not inventory or not isinstance(startup_refinement, tuple)
                or len(startup_refinement) != 2
                or any(isinstance(x, bool) or not isinstance(x, Integral)
                       for x in startup_refinement)
                or startup_refinement[0] < 1 or startup_refinement[1] < 2):
            raise ValueError('startup_refinement requires inventory and integers (intervals >= 1, subdivisions >= 2)')
    if transport_substeps is not None and (
            not inventory or isinstance(transport_substeps, bool)
            or not isinstance(transport_substeps, Integral) or transport_substeps < 1):
        raise ValueError('transport_substeps requires inventory and a positive integer')
    if inventory:
        dz = grid.spacing(bed.length_m)
        speed = operators['superficial_velocity']
        if not (isfinite(dz) and dz > 0 and isfinite(speed) and speed >= 0):
            raise ValueError('inventory requires positive spacing and nonnegative velocity')
    if velocity == 'psu-variable':
        us0 = operators['superficial_velocity']
        inert_feed, f_inj = operators['inert_feed_fraction'], operators['injector_fraction']
        if not (isfinite(float(us0)) and us0 >= 0 and isfinite(float(inert_feed))
                and 0 < inert_feed <= 1 and isfinite(float(f_inj)) and 0 < f_inj <= 1):
            raise ValueError('invalid PSU expansion metadata')
        courant = us0 / bed.void_fraction * dt / grid.spacing(bed.length_m)
        if not inventory and courant > .9:
            raise ValueError('PSU explicit expansion Courant number exceeds the original 0.9 guard')
        injected = operators['injector_species']
        if injected is not None and injected not in gas:
            raise ValueError('injector species is absent from mech.gas')
        weight = jnp.asarray([1.0/f_inj if name == injected else 1.0 for name in gas])
    basis = mech.activity_basis
    if basis == 'mole_fraction':
        activity = lambda C: C / total
    elif basis == 'partial_pressure':
        rt = mech.gas_constant * operators['temperature_K']
        if not isfinite(float(rt)) or rt <= 0:
            raise ValueError('positive finite gas constant required')
        activity = lambda C: C * rt
    elif basis == 'concentration':
        activity = lambda C: C
    else:
        raise ValueError('unsupported activity_basis')
    gas_index = {name: i for i, name in enumerate(gas)}

    def product(step, side, sites, gas_side, theta, y):
        value = jnp.asarray(1., theta.dtype)
        for index, power in step[side].items():
            value = value * theta[index] ** power
        if step[sites]:
            vacancy = _free_sites(theta) if kinetic_only else 1.0 - jnp.sum(theta)
            value = value * vacancy ** step[sites]
        if step[gas_side] is not None:
            value = value * y[gas_index[step[gas_side]]]
        return value

    if rate_precision != 'standard':
        from ._guarded_rates import compile_guarded_rates
        guarded = compile_guarded_rates(steps, gas_index, ns, adaptive_rtol=rate_rtol)

    def speeds(k):
        return jnp.ones(len(steps), k.dtype).at[jnp.asarray(log_speed_steps)].set(
            jnp.exp(k[slots:]))

    def rates(C, theta, k):
        y = activity(C)
        if rate_precision != 'standard':
            if k.shape != (slots + len(log_speed_steps),):
                raise ValueError('wrong packed rate and log speed shape')
            net = guarded(theta, y, k[:slots])
            return net * speeds(k) if log_speed_steps else net
        if qss_program is not None:
            return qss_program.evaluate(theta, y, k)['rates']
        values = []
        for position in kinetic:
            s = steps[position]
            net = k[s['forward_index']] * product(s, 'reactants', 'rate_sites', 'gas_reactant', theta, y)
            if s['reverse_index'] is not None:
                net = net - k[s['reverse_index']] * product(s, 'products', 'sites_right', 'gas_product', theta, y)
            values.append(net)
        return jnp.stack(values) if values else jnp.zeros((0,), C.dtype)

    def constraints(C, theta, k):
        y = activity(C)
        values = []
        for position in equilibrium:
            s = steps[position]
            K = k[s['equilibrium_index']]
            pf = product(s, 'reactants', 'sites_left', 'gas_reactant', theta, y)
            pr = product(s, 'products', 'sites_right', 'gas_product', theta, y)
            values.append((K*pf-pr)/(1.0+K))
        return jnp.stack(values) if values else jnp.zeros((0,), C.dtype)

    def field_valid(C):
        valid = jnp.all(jnp.isfinite(C)) & jnp.all(C >= 0)
        if velocity == 'psu-variable':
            valid = valid & jnp.all(total-C@weight > 0)
        return valid

    def domain(C, theta, k):
        site_limit = 1.0
        if scaled is not None and None in scaled[2]:
            site_limit += 8 * jnp.finfo(theta.dtype).eps
        within_sites = _within_sites(theta) if kinetic_only else jnp.sum(theta) <= site_limit
        constants = k[:slots] if log_speed_steps else k
        valid = (field_valid(C) & jnp.all(jnp.isfinite(theta)) & jnp.all(theta >= 0)
                & within_sites & jnp.all(jnp.isfinite(k)) & jnp.all(constants >= 0)
                & (jnp.all(k[jnp.asarray([steps[i]['equilibrium_index'] for i in equilibrium], dtype=jnp.int32)] > 0)))
        if log_speed_steps:
            factors = speeds(k)
            valid = valid & jnp.all(jnp.isfinite(factors) & (factors > 0))
        if qss_program is not None:
            valid = valid & qss_program.evaluate(theta, activity(C), k)['valid']
        if scaled is not None:
            for i in scaled[2]:
                if i is not None:
                    valid = valid & (theta[i] == 0)
            if chemistry == 'lump':
                valid = valid & (jnp.sum(theta) < 1)
        return valid

    Gk, Sk, Ge, Se = matrices
    def exchange(theta, k):
        # Each gas term is affine at fixed coverage. Evaluate the loss
        # coefficient directly to avoid subtracting near-equal sources.
        one = activity(jnp.ones(ng, theta.dtype))
        source = jnp.zeros_like(one)
        loss = jnp.zeros_like(one)
        if log_speed_steps:
            factors = speeds(k)
        for pos in kinetic:
            step = steps[pos]
            left, right = step['gas_reactant'], step['gas_product']
            if left is None and right is None:
                continue
            i = gas_index[left if left is not None else right]
            forward = k[step['forward_index']] * product(
                step, 'reactants', 'rate_sites', 'gas_reactant', theta, one)
            reverse = 0.
            if step['reverse_index'] is not None:
                reverse = k[step['reverse_index']] * product(
                    step, 'products', 'sites_right', 'gas_product', theta, one)
            if log_speed_steps:
                forward, reverse = factors[pos]*forward, factors[pos]*reverse
            source = source.at[i].add(reverse if left is not None else forward)
            loss = loss.at[i].add(forward if left is not None else reverse)
        return source, loss

    factory = build_declared_node if node_factory is None else node_factory
    if not callable(factory):
        raise TypeError('node_factory must be callable or None')
    options = dict(
        kinetic_rates=rates, constraints=constraints, admissible=domain,
        gas_kinetic=Gk, surface_kinetic=Sk, gas_equilibrium=Ge, surface_equilibrium=Se,
        residual_bounds=(residual_atol,)*(ng+ns+ne),
        initialization='preserve', iterations=iterations)
    if inventory:
        from circx.core.integration.adaptive_transport import replay_transport
        if kinetic_only:
            from ._finite_inventory import build_kinetic_node
            # Gas balance and unknown share concentration units. Coverage is
            # already dimensionless. A binary reference keeps conversions
            # exact in the normal range. The original residual certifies each step.
            reference = ldexp(1., frexp(float(total))[1] - 1)
            if reference != 1.:
                scale = (reference,) * ng + (1.,) * ns
                options.update(state_scales=scale, row_scales=scale)
            if quadratic_retry:
                options['quadratic_retry'] = True
            if log_speed_steps:
                options['speed_factors'] = speeds
            builder, declaration = build_kinetic_node, steps
        else:
            builder, declaration = build_dissociation_node, pivot
        node = builder(declaration, exchange, **options, gas_mode='prescribed')
        finite = builder(declaration, exchange, **options, gas_mode='finite')
        co = dt * speed / (2 * bed.void_fraction * dz)
        fo = jnp.asarray(operators['dispersion']) * (dt / (2 * dz**2))
        if (fo.shape != (ng,) or jnp.iscomplexobj(fo) or not isfinite(co)
                or not jnp.all(jnp.isfinite(fo) & (fo >= 0))):
            raise ValueError('finite Courant number and nonnegative dispersion per gas required')
        feed = inert_feed if velocity == 'psu-variable' else None
        weights = weight if feed is not None else jnp.ones(ng)
        # At feed composition Co * feed / carrier**2 reduces to Co / feed.
        # Freeze the schedule for AD. Both RK stages recheck actual headroom.
        estimate = co if feed is None else co / feed
        if transport_substeps is None:
            load = 2 * (estimate + float(jnp.max(fo))) / transport_target
            if not isfinite(load) or load > 4096:
                raise ValueError('refine dt or specify transport_substeps for this grid')
            count = max(1, ceil(load))
        else:
            count = int(transport_substeps)
        schedule = jnp.full((count,), 1. / count, dtype=fo.dtype)
        stencil = (convection if convection in HIGHER_SCHEMES
                   else 'smooth_' + convection)
    elif scaled is not None:
        node = build_scaled_node(mech, scaled, activity, domain, residual_atol, iterations)
    else:
        node = factory(**options, gas_mode='prescribed')
    nodes = jax.vmap(lambda C, theta, k: node.step(C, theta, k, dt, beta, divisor),
                     in_axes=(0, 0, None))

    def expansion(C):
        non_inert = C@weight
        inert_local = total-non_inert
        u_local = us0*total*inert_feed/inert_local
        grad_c, grad_total = G@C, G@non_inert
        u_in = u_local[1:]
        drift = -(u_in-us0)[:, None]/bed.void_fraction*grad_c
        expand = -(C[1:]/bed.void_fraction)*(u_in/inert_local[1:]*grad_total)[:, None]
        return drift+expand

    def ordinary_reaction(C, theta, k, step=dt):
        if inventory:
            inlet = node.step(C[0], theta[0], k, step, beta, divisor)
            def interior(c, t):
                return finite.step(c, t, k, step, beta, divisor)

            def seed_from_half(c, t):
                # Proposals have no derivative path, including rejected NaNs.
                # Only the full-interval root supplies the solution and tangent.
                sg = jax.lax.stop_gradient

                def proposal(h):
                    trial = finite.step(sg(c), sg(t), sg(k), h, beta, divisor)
                    return jnp.concatenate((trial['gas'], trial['surface'])), trial['certificate']['valid']

                seed, valid = proposal(step)
                guess = jax.lax.cond(valid, lambda: seed, lambda: proposal(.5*step)[0])
                return finite.step(c, t, k, step, beta, divisor, seed=sg(guess))

            def all_cells(fn):
                return jax.vmap(fn)(C[1:], theta[1:])

            if startup_seed and iterations:
                inside = jax.lax.cond(jnp.all(theta[1:] == 0),
                                      lambda: all_cells(seed_from_half), lambda: all_cells(interior))
            else:
                inside = all_cells(interior)
            result = jax.tree.map(lambda a, b: jnp.concatenate((a[None], b)), inlet, inside)
            updated = result['gas']
        else:
            result = nodes(C, theta, k)
            updated = result['gas_if_inventory_updated']
            if velocity == 'psu-variable':
                updated = updated.at[1:].add(dt*expansion(C))
        return dict(gas=updated, surface=result['surface'],
                    raw_residual=result['certificate']['raw_residual'],
                    valid=jnp.all(result['certificate']['valid']),
                    gas_increment=result['gas_increment'],
                    kinetic_extent=result['kinetic_extent'],
                    equilibrium_extent=result['equilibrium_extent'],
                    constraint_at_inventory_update=result['constraint_at_inventory_update'])

    react = ordinary_reaction
    if kinetic_only and iterations and jax.config.x64_enabled:
        from ._coupled_extents import build_extents
        gas_scale = 1. / float(total) if basis == 'mole_fraction' else (
            float(rt) if basis == 'partial_pressure' else 1.)
        risk, correct = build_extents(steps, gas_index, Gk, Sk, beta, divisor, gas_scale,
                                      total, basis, domain, iterations, residual_atol,
                                      slots, log_speed_steps)

        def react(C, theta, k, step=dt):
            def ordinary():
                result = ordinary_reaction(C, theta, k, step)
                result['state_low'] = jnp.zeros_like(jnp.column_stack((C, theta)))
                return result
            if C.dtype != jnp.float64:
                return ordinary()
            return jax.lax.cond(risk(k, step), lambda: correct(C, theta, k, step), ordinary)

    def transport(C, inlet_mid, fraction):
        if inventory:
            trial = replay_transport(C/total, inlet_mid/total, co*fraction, fo*fraction, weights, feed,
                                     scheme=stencil, schedule=schedule)
            return trial.state*total
        return jnp.einsum('snm,ms->ns', P, C)+q.T*inlet_mid

    def advance(k, carry, inlet_mid, fraction=1.):
        C, theta, worst, valid = carry
        middle = transport(C, inlet_mid, fraction)
        full = jnp.vstack((inlet_mid[None, :], middle))
        result = react(full, theta, k, dt*fraction)
        updated = transport(result['gas'][1:], inlet_mid, fraction)
        residual = jnp.max(jnp.abs(result['raw_residual']))
        after_first_cn = field_valid(full)
        after_reaction = field_valid(result['gas'][1:])
        after_second_cn = field_valid(updated)
        valid = (valid & result['valid'] & after_first_cn
                 & after_reaction & after_second_cn
                 & jnp.isfinite(residual))
        factor = jax.lax.stop_gradient(jnp.where(valid, 1., jnp.nan))
        carry = (updated*factor, result['surface']*factor,
                 jnp.where(valid, jnp.maximum(worst, residual), jnp.inf), valid)
        # These are observed separately: a converged prescribed-gas node may
        # still make an inadmissible explicit inventory or second CN endpoint.
        observed = dict(local_root_valid=result['valid'], local_residual=residual,
            first_cn_domain=after_first_cn, reaction_inventory_domain=after_reaction,
            second_cn_domain=after_second_cn)
        return carry, observed

    def inputs(k, inlet, theta0, c0):
        arrays = tuple(jnp.asarray(a) for a in (k, inlet, theta0, c0))
        if any(jnp.issubdtype(a.dtype, jnp.complexfloating) for a in arrays):
            raise TypeError('real rate, inlet and initial-state arrays required')
        dtype = jnp.result_type(*arrays, P, q, G, 0.)
        k, inlet, theta0, c0 = (a.astype(dtype) for a in arrays)
        if (k.shape != (slots + len(log_speed_steps),) or inlet.ndim != 2 or inlet.shape[0] < 1
                or inlet.shape[1] != ng or theta0.shape != (n, ns) or c0.shape != (n-1, ng)):
            raise ValueError('k/inlet/theta0/c0 shape or complete derived-slot order mismatch')
        valid = (jnp.all(jnp.isfinite(P)) & jnp.all(jnp.isfinite(q)) & jnp.all(jnp.isfinite(G))
                 & field_valid(inlet) & field_valid(c0)
                 & jnp.all(jax.vmap(lambda C, th: domain(C, th, k))(
                     jnp.vstack((inlet[0:1], c0)), theta0)))
        return k, inlet, theta0, c0, valid

    def finish(values, worst, valid):
        factor = jax.lax.stop_gradient(jnp.where(valid, 1., jnp.nan))
        return tuple(v*factor for v in values), jnp.where(valid, worst, jnp.inf)

    def march(k, inlet, theta0, c0, valid, select):
        initial = (c0, theta0, jnp.asarray(0., c0.dtype), valid)
        midpoints = .5*(inlet[1:]+inlet[:-1])

        def ordinary(carry, midpoint):
            carry, info = advance(k, carry, midpoint)
            return carry, select(carry, info)

        if startup_refinement is None or not len(midpoints):
            return jax.lax.scan(ordinary, initial, midpoints)

        intervals, parts = startup_refinement
        stop = min(intervals, len(midpoints))
        weights = ((jnp.arange(parts, dtype=inlet.dtype) + .5)/parts)[:, None]

        def refined(carry, endpoints):
            left, right = endpoints
            mids = (1 - weights)*left + weights*right
            carry, info = jax.lax.scan(lambda c, x: advance(k, c, x, 1./parts), carry, mids)
            # Diagnostics on an output interval include every internal solve.
            interval = {name: jnp.max(v) if name == 'local_residual' else jnp.all(v)
                        for name, v in info.items()}
            return carry, select(carry, interval)

        carry, early = jax.lax.scan(refined, initial, (inlet[:stop], inlet[1:stop+1]))
        if stop == len(midpoints):
            return carry, early
        carry, late = jax.lax.scan(ordinary, carry, midpoints[stop:])
        return carry, jax.tree.map(lambda a, b: jnp.concatenate((a, b)), early, late)

    @jax.jit
    def integrate(k, inlet, theta0, c0):
        k, inlet, theta0, c0, valid = inputs(k, inlet, theta0, c0)
        (_, _, worst, valid), (cs, ts) = march(
            k, inlet, theta0, c0, valid, lambda c, info: c[:2])
        fields, worst = finish((jnp.concatenate((c0[None], cs)),
                                jnp.concatenate((theta0[None], ts))), worst, valid)
        return fields[0], fields[1], worst

    @jax.jit
    def integrate_outlet(k, inlet, theta0, c0):
        k, inlet, theta0, c0, valid = inputs(k, inlet, theta0, c0)
        (_, _, worst, valid), last = march(
            k, inlet, theta0, c0, valid, lambda c, info: c[0][-1])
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
        (_, _, worst, valid), (cs, ts, observed) = march(
            k, inlet, theta0, c0, valid, lambda c, info: (c[0], c[1], info))
        fields, worst = finish((jnp.concatenate((c0[None], cs)),
                                jnp.concatenate((theta0[None], ts))), worst, valid)
        gas_field, surface_field = fields
        full = jnp.concatenate((inlet[:, None, :], gas_field), axis=1)
        endpoint = jax.vmap(jax.vmap(lambda C, th: constraints(C, th, k)))(full, surface_field)
        endpoint_domain = jax.vmap(jax.vmap(lambda C, th: domain(C, th, k)))(full, surface_field)
        # Keep legacy diagnostic names for existing clients.
        details = dict(observed, first_transport_domain=observed['first_cn_domain'],
            second_transport_domain=observed['second_cn_domain'], endpoint_constraint=endpoint,
            endpoint_qe_within_bounds=jnp.all(jnp.isfinite(endpoint)
                & (jnp.abs(endpoint) <= residual_atol), axis=-1),
            endpoint_domain=endpoint_domain, trajectory_valid=valid)
        return gas_field, surface_field, worst, details

    def all_outlets(k, inlet, theta0, c0):
        last, _ = integrate_outlet(k, inlet, theta0, c0)
        return last/total

    def outlet(k, inlet, theta0, c0, species):
        if species not in gas_index:
            raise ValueError('requested outlet species is absent from mech.gas')
        return all_outlets(k, inlet, theta0, c0)[:, gas_index[species]]

    outlet.all = all_outlets
    outlet.with_certificate = integrate_outlet
    # Extra component observability for explicit adapter controls. These do not
    # replace the whole-trajectory gate or promise post-transport QE consistency.
    integrate.node = node
    integrate.reaction_step = react
    integrate.with_diagnostics = with_diagnostics
    integrate.contract = dict(operator='cn-prescribed-qss-be-cn' if qss_program else 'cn-prescribed-qe-be-cn',
        chemistry=chemistry, startup='preserve',
        gas_mode='prescribed', gas_order=gas, adsorbate_order=ads,
        kinetic_positions=tuple(kinetic), equilibrium_positions=tuple(equilibrium),
        rate_basis=rate_basis, residual_atol=residual_atol, iterations=iterations,
        convergence_certificate='maximum raw augmented local residual; infinity on rejection',
        endpoint_qe_enforced=False, whole_trajectory_nan_on_failure=True)
    if qss_program is not None:
        integrate.contract['qss_declaration_sha256'] = qss_program.description['declaration_sha256']
    integrate.contract['node_root_route'] = ('canonical-feasible-root' if node_factory is None
        else getattr(node_factory, 'route_name', 'caller-supplied-node-factory'))
    if scaled is not None:
        integrate.contract.update(operator='cn-prescribed-' + chemistry + '-be-cn',
                                  node_root_route='scaled-coordinate-feasible-root')
    if inventory:
        integrate.contract.update(operator='rk2-finite-qe-be-rk2', gas_mode='finite-interior',
                                  node_root_route='dissociation', transport=stencil,
                                  transport_substeps=count)
        if kinetic_only:
            integrate.contract.update(operator='rk2-finite-be-rk2', node_root_route='kinetic',
                                      rate_precision=rate_precision)
            if iterations and jax.config.x64_enabled:
                integrate.contract['extent_correction'] = 'turnover-screened-two-word'
        if rate_precision == 'adaptive':
            integrate.contract['rate_rtol'] = rate_rtol
            integrate.rate_mask = lambda C, theta, k: guarded.mask(theta, activity(C), k[:slots])
        if quadratic_retry:
            integrate.contract['quadratic_retry'] = True
        if log_speed_steps:
            integrate.contract['log_speed_steps'] = log_speed_steps
        if startup_seed:
            integrate.contract['startup_seed'] = 'half-step-proposal'
        if startup_refinement is not None:
            integrate.contract['startup_refinement'] = startup_refinement
        integrate.finite_node = finite
    return integrate, outlet
