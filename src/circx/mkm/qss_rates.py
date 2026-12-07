"""Experimental TCAT denominator-QSS compiler; rates only, no solver.

The input is an already parsed Mechanism. Activities and the full packed
free+derived constants are live numerical inputs. No thermochemical map,
reduction, implicit node, trajectory, or failed-lane AD policy is supplied.
"""
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
from numbers import Integral, Real
from types import SimpleNamespace


def describe_qss(mech):
    """Validate static declarations without importing a numerical library."""
    gas, ads = tuple(mech.gas), tuple(mech.adsorbates)
    free, derived = tuple(mech.constant_names), tuple(mech.derived_names)
    names = free + derived
    if (not gas or not ads or not names or
            any(not isinstance(x, str) or not x for x in gas+ads+names) or
            any(len(set(x)) != len(x) for x in (gas, ads, names))):
        raise ValueError("nonempty unique gas, adsorbate and packed constant names required")
    if type(mech.n_slots) is not int or mech.n_slots != len(names):
        raise ValueError("n_slots must include every free and derived constant")
    if getattr(mech, "quasi_steady", ()) or tuple(mech.equilibrated_steps):
        raise NotImplementedError("vanished coordinates and QE rows are outside this rate compiler")
    if mech.activity_basis not in ("mole_fraction", "partial_pressure", "concentration"):
        raise NotImplementedError("unknown activity convention")
    gi = {name: i for i, name in enumerate(gas)}
    used, q_slots, derived_declarations = set(), [], []
    steps = deepcopy(tuple(mech.steps))
    if not steps:
        raise ValueError("at least one declared reaction required")

    def integer(value, label, upper=None):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(label+" must be a nonnegative integer")
        if upper is not None and value >= upper:
            raise ValueError(label+" is out of range")
        return int(value)

    def slot(value, label):
        value = integer(value, label, len(names))
        used.add(value)
        return value

    def powers(mapping, label):
        if not isinstance(mapping, dict):
            raise TypeError(label+" must be an indexed mapping")
        return tuple((integer(i, label+" index", len(ads)), integer(p, label+" power"))
                     for i, p in mapping.items())

    def unit_gas_side(text):
        # The pinned parsed DTO stores one gas name, not its stoichiometric
        # coefficient. Refuse declarations whose information it would lose.
        gases = []
        for token in text.split("+"):
            head = token.strip().split(None, 1)
            coefficient = 1
            name = token.strip()
            if len(head) == 2 and head[0].isdigit():
                coefficient, name = int(head[0]), head[1].strip()
            if name in gi:
                if coefficient != 1:
                    raise NotImplementedError("nonunit gas stoichiometry is absent from the parsed DTO")
                gases.append(name)
        if len(gases) > 1:
            raise NotImplementedError("multiple gases on one side are absent from the parsed DTO")
        return gases[0] if gases else None

    frozen = []
    gas_rows = [[0]*len(steps) for _ in gas]
    surface_rows = [[0]*len(steps) for _ in ads]
    for j, step in enumerate(steps):
        if step.get("forward_unit") or step.get("reverse_unit"):
            raise NotImplementedError("unit reference terms belong to the vanished-coordinate compiler")
        constraint = step["constraint"]
        if constraint is not None and not (
                constraint.get("kind") == "thermodynamic_closure"
                and not constraint.get("equilibrated", False)):
            raise NotImplementedError("only kinetic or non-QE closure directions are supported")
        if step["equilibrium_index"] is not None:
            raise ValueError("unexpected equilibrium slot")
        if type(step["reversible"]) is not bool:
            raise TypeError("reversible must be Boolean")
        left, right = integer(step["sites_left"], "sites_left"), integer(step["sites_right"], "sites_right")
        rate_sites = integer(step["rate_sites"], "rate_sites")
        if rate_sites != left:
            raise NotImplementedError("modified vacancy powers belong to the lumped compiler")
        reactants, products = powers(step["reactants"], "reactant"), powers(step["products"], "product")
        fwd = slot(step["forward_index"], "forward_index")
        rev = slot(step["reverse_index"], "reverse_index") if step["reversible"] else None
        if not step["reversible"] and (step["reverse_index"] is not None or constraint is not None):
            raise ValueError("irreversible step has a reverse or closure declaration")
        if constraint is None and (fwd >= len(free) or (rev is not None and rev >= len(free))):
            raise ValueError("ordinary kinetic coefficients must occupy free slots")
        if constraint is not None and (rev is None or rev < len(free)):
            raise ValueError("closure reverse must occupy a caller-supplied derived slot")
        gleft, gright = step["gas_reactant"], step["gas_product"]
        if any(g is not None and g not in gi for g in (gleft, gright)):
            raise ValueError("reaction names an absent gas")
        sides = step["equation"].split("->")
        if len(sides) != 2 or tuple(unit_gas_side(side) for side in sides) != (gleft, gright):
            raise ValueError("equation and parsed gas identities disagree")
        for i, p in reactants:
            surface_rows[i][j] -= p
        for i, p in products:
            surface_rows[i][j] += p
        if gleft is not None:
            gas_rows[gi[gleft]][j] -= 1
        if gright is not None:
            gas_rows[gi[gright]][j] += 1
        block, terms = step["denominator"], []
        constant = 1.
        if block is not None:
            if set(block) != {"constant_term", "terms"} or not isinstance(block["terms"], (list, tuple)):
                raise ValueError("unsupported denominator schema")
            constant = block["constant_term"]
            if isinstance(constant, bool) or not isinstance(constant, Real) or not isfinite(constant) or constant < 0:
                raise ValueError("nonnegative finite constant denominator term required")
            for term in block["terms"]:
                if not {"slot", "name", "derived"} <= set(term) or set(term)-{
                        "slot", "name", "derived", "adsorbates", "sites", "gas"}:
                    raise ValueError("unsupported denominator term schema")
                qi = slot(term["slot"], "Q slot")
                if term["name"] != names[qi] or (term["derived"] is None) != (qi < len(free)):
                    raise ValueError("denominator name/free-derived slot mismatch")
                if term["derived"] is not None:
                    if not isinstance(term["derived"], dict):
                        raise TypeError("derived Q rule must be a declared mapping")
                    derived_declarations.append(dict(name=term["name"], **term["derived"]))
                factors = powers(term.get("adsorbates", {}), "denominator")
                sites = integer(term.get("sites", 0), "denominator vacancy power")
                gf = term.get("gas")
                if gf is not None and (not isinstance(gf, (tuple, list)) or len(gf) != 2 or gf[0] not in gi):
                    raise ValueError("invalid denominator gas factor")
                gas_factor = None if gf is None else (gi[gf[0]], integer(gf[1], "denominator gas power"))
                terms.append((qi, factors, sites, gas_factor))
                q_slots.append(qi)
        frozen.append((fwd, rev, reactants, products, left, right,
                       None if gleft is None else gi[gleft], None if gright is None else gi[gright],
                       float(constant), tuple(terms)))
    if not q_slots:
        raise ValueError("this prototype requires an actual denominator declaration")
    if len(set(q_slots)) != len(q_slots) or used != set(range(len(names))):
        raise ValueError("duplicate Q slots or unused/missing packed constants")
    q_derived = tuple(deepcopy(mech.derived_terms))
    if q_derived != tuple(derived_declarations):
        raise ValueError("derived Q metadata disagrees with the rate-law declarations")
    expected_q = tuple(names[i] for i in q_slots if i >= len(free))
    if tuple(t["name"] for t in q_derived) != expected_q:
        raise ValueError("derived denominator order must match parsed declaration order")
    prefix_count = len(derived)-len(q_derived)
    if prefix_count < 0 or derived[prefix_count:] != expected_q:
        raise ValueError("derived Q slots must follow the closure-derived prefix")
    available = list(free + derived[:prefix_count])
    packing = []
    for term in q_derived:
        if set(term) != {"name", "kind", "of"} or term["kind"] not in ("ratio", "product"):
            raise ValueError("only explicit ratio/product derived Q rules are supported")
        pair = term["of"]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(x not in available for x in pair):
            raise ValueError("derived Q rule has an unknown, forward or cyclic dependency")
        packing.append((term["kind"], available.index(pair[0]), available.index(pair[1])))
        available.append(term["name"])
    identity = dict(spec_id=mech.spec_id, gas=gas, adsorbates=ads, free_names=free,
                    derived_names=derived, steps=steps, derived_terms=q_derived,
                    activity_basis=mech.activity_basis)
    return dict(identity=identity,
                declaration_sha256=sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                document_sha256=sha256(json.dumps(mech.document, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                steps=tuple(frozen), gas_stoichiometry=gas_rows, surface_stoichiometry=surface_rows,
                q_slots=tuple(q_slots), n_free=len(free), n_slots=len(names),
                closure_prefix_count=prefix_count, packing=tuple(packing))


def compile_qss_rates(mech):
    """Return evaluate(theta, activity, packed) and pack(free, closure_prefix).

    `evaluate` leaves the raw rational expression intact, even at invalid trial
    inputs. Its `valid` Boolean is a POINT domain certificate, not a root,
    trajectory or derivative guarantee. Callers must reject invalid points.
    No clipping, denominator floor, masked gradient or numerical root is added.
    `pack` computes only declared Q ratio/product rules; closure values remain
    live inputs supplied by the caller's separately identified physical map.
    """
    description = describe_qss(mech)
    import jax.numpy as jnp
    ns, ng = len(mech.adsorbates), len(mech.gas)
    activity_basis = description["identity"]["activity_basis"]

    def vector(x, size, name):
        x = jnp.asarray(x)
        if x.shape != (size,):
            raise ValueError(name+" has the wrong complete vector shape")
        if jnp.issubdtype(x.dtype, jnp.complexfloating):
            raise TypeError(name+" must be real")
        return x

    def pack(free, closure_prefix):
        free = vector(free, description["n_free"], "free constants")
        closure = vector(closure_prefix, description["closure_prefix_count"], "closure-derived prefix")
        dtype = jnp.result_type(free, closure, 0.)
        values = [x.astype(dtype) for x in (*free, *closure)]
        for kind, i, j in description["packing"]:
            values.append(values[i]/values[j] if kind == "ratio" else values[i]*values[j])
        return jnp.stack(values)

    def evaluate(theta, activity, packed):
        theta = vector(theta, ns, "surface")
        activity = vector(activity, ng, "activity")
        packed = vector(packed, description["n_slots"], "packed free+derived constants")
        dtype = jnp.result_type(theta, activity, packed, 0.)
        theta, activity, packed = (x.astype(dtype) for x in (theta, activity, packed))
        vacancy = 1.-jnp.sum(theta)
        rates, denominators, forwards, reverses = [], [], [], []
        for fwd, rev, reactants, products, left, right, gleft, gright, constant, terms in description["steps"]:
            f = packed[fwd]
            for i, p in reactants:
                f = f*theta[i]**p
            f = f*vacancy**left
            if gleft is not None:
                f = f*activity[gleft]
            b = jnp.asarray(0., dtype=dtype)
            if rev is not None:
                b = packed[rev]
                for i, p in products:
                    b = b*theta[i]**p
                b = b*vacancy**right
                if gright is not None:
                    b = b*activity[gright]
            d = jnp.asarray(constant, dtype=dtype)
            for qi, factors, sites, gas_factor in terms:
                value = packed[qi]
                for i, p in factors:
                    value = value*theta[i]**p
                if sites:
                    value = value*vacancy**sites
                if gas_factor is not None:
                    i, p = gas_factor
                    value = value*activity[i]**p
                d = d+value
            forwards.append(f); reverses.append(b); denominators.append(d)
            rates.append((f-b)/d)
        rates, denominators = jnp.stack(rates), jnp.stack(denominators)
        surface = jnp.asarray(description["surface_stoichiometry"], dtype=dtype)@rates
        gas = jnp.asarray(description["gas_stoichiometry"], dtype=dtype)@rates
        finite_inputs = jnp.all(jnp.isfinite(jnp.concatenate((theta, activity, packed))))
        input_domain = (finite_inputs & jnp.all(theta >= 0) & (vacancy >= 0)
                        & jnp.all(activity >= 0) & jnp.all(packed >= 0))
        if activity_basis == "mole_fraction":
            input_domain = input_domain & (jnp.sum(activity) <= 1.)
        denominator_valid = jnp.all(jnp.isfinite(denominators) & (denominators > 0))
        finite_outputs = jnp.all(jnp.isfinite(jnp.concatenate((rates, surface, gas))))
        return dict(rates=rates, surface_source=surface, gas_source=gas,
                    denominator=denominators, vacancy=vacancy,
                    forward_numerator=jnp.stack(forwards), reverse_numerator=jnp.stack(reverses),
                    input_valid=input_domain, denominator_valid=denominator_valid,
                    finite_outputs=finite_outputs, valid=input_domain & denominator_valid & finite_outputs)

    return SimpleNamespace(evaluate=evaluate, pack=pack, description=description)
