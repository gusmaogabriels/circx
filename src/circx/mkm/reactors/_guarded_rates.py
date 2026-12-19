"""JIT-compatible compensated mass action for finite inventory nodes.

Use two binary64 words until the complete forward-minus-reverse subtraction.
Keep the rounding steps of TwoSum and Dekker splitting separate under JIT.
Assumes well-scaled normal arithmetic without overflow or underflow.
"""
import jax
import jax.numpy as jnp

_round = jax.lax.optimization_barrier


def _sum(a, b):
    s = _round(a + b)
    v = _round(s - a)
    return s, _round(_round(a - _round(s - v)) + _round(b - v))


def _split(a):
    scaled = _round(134217729.0 * a)
    high = _round(scaled - _round(scaled - a))
    return high, _round(a - high)


def _add(x, y):
    s, err = _sum(x[0], y[0])
    return _sum(s, _round(err + _round(x[1] + y[1])))


def _multiply(x, y):
    a, b = x[0], y[0]
    p = _round(a * b)
    h, l = _split(a)
    u, v = _split(b)
    err = _round(_round(h * u) - p)
    err = _round(err + _round(h * v))
    err = _round(err + _round(l * u))
    err = _round(err + _round(l * v))
    cross = _round(_round(a * y[1]) + _round(x[1] * b))
    return _sum(p, _round(err + cross))


def compile_guarded_rates(steps, gas_index, ns, *, adaptive_rtol=None):
    """Pack both directions into a single vector of static monomials."""
    vacancy = ns + len(gas_index)
    unit = vacancy + 1
    slots, terms = [], []
    for step in steps:
        for direction, side, sites, gas in (
            ('forward_index', 'reactants', 'rate_sites', 'gas_reactant'),
            ('reverse_index', 'products', 'sites_right', 'gas_product'),
        ):
            slot = step[direction]
            slots.append(-1 if slot is None else slot)
            factors = []
            if slot is not None:
                for i, power in step[side].items():
                    factors.extend([i] * power)
                factors.extend([vacancy] * step[sites])
                if step[gas] is not None:
                    factors.append(ns + gas_index[step[gas]])
            terms.append(factors)
    columns = tuple(tuple(row[i] if i < len(row) else unit for row in terms)
                    for i in range(max(map(len, terms))))

    def inputs(theta, activity, k):
        if any(a.dtype != jnp.float64 for a in (theta, activity, k)):
            raise TypeError("guarded rates require float64 activities, coverages and constants")
        zero = jnp.zeros((), theta.dtype)
        one = jnp.ones((), theta.dtype)
        free = (one, zero)
        for value in theta:
            free = _add(free, (-value, zero))
        high = jnp.concatenate((theta, activity, jnp.stack((free[0], one))))
        low = jnp.zeros_like(high).at[vacancy].set(free[1])
        # The last slot is a constant zero for absent reverse reactions.
        constants = jnp.append(k, zero)[jnp.asarray(slots)]
        return high, low, constants

    def compensated(high, low, constants):
        rates = constants, jnp.zeros_like(constants)
        for idx in columns:
            idx = jnp.asarray(idx)
            rates = _multiply(rates, (high[idx], low[idx]))
        h, l = rates
        net, err = _add((h[::2], l[::2]), (-h[1::2], -l[1::2]))
        return net + err

    def screen(high, constants):
        # Estimate relative product roundoff without dividing by a small net.
        gross = constants
        for idx in columns:
            gross = _round(gross * high[jnp.asarray(idx)])
        left, right = gross[::2], gross[1::2]
        net = _round(left - right)
        magnitude = jnp.abs(left) + jnp.abs(right)
        scale = (len(columns) + 2) * jnp.finfo(net.dtype).eps
        use = ((scale * magnitude > adaptive_rtol * jnp.abs(net))
               | ((magnitude > 0) & (net == 0)) | ~jnp.isfinite(magnitude))
        return net, jax.lax.stop_gradient(use)

    def evaluate(theta, activity, k):
        high, low, constants = inputs(theta, activity, k)
        if adaptive_rtol is None:
            return compensated(high, low, constants)
        net, use = screen(high, constants)
        # Explicit selection keeps the implicit transpose valid under vmap.
        # XLA may evaluate both candidates even when no row needs guarding.
        return jnp.where(use, compensated(high, low, constants), net)

    if adaptive_rtol is not None:
        def mask(theta, activity, k):
            high, _, constants = inputs(theta, activity, k)
            return screen(high, constants)[1]
        evaluate.mask = mask
    return evaluate
