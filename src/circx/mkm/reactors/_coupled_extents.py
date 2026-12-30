"""Full-step mass-action correction in reaction extent coordinates.

An extent changes every affected inventory at once. Retain both words until
the residual and feasibility checks have finished. Transport takes the rounded
state. Differentiate the accepted equations, never a Newton iteration.
"""
import jax
import jax.numpy as jnp

from ._guarded_rates import _add, _multiply


def _pair(a):
    return a, jnp.zeros_like(a)


def _sub(x, y):
    return _add(x, (-y[0], -y[1]))


def _nonnegative(x):
    return (x[0] > 0) | ((x[0] == 0) & (x[1] >= 0))


def _solve(matrix, rhs):
    row = jnp.max(jnp.abs(matrix), axis=-1, keepdims=True)
    return jnp.linalg.solve(matrix / row, rhs[..., None] / row)[..., 0]


def build_extents(steps, gas_index, gas_matrix, surface_matrix, beta, divisor,
                  scale, total, basis, domain, iterations, tolerance, slots, log_steps):
    """Compile a batch with prescribed gas in the first row only."""
    ng, ns, nr = len(gas_index), len(surface_matrix), len(steps)
    size = ng + ns
    idx, terms, bounds = [], [], []
    for rule in steps:
        for direction, gas, side, sites in (
            ('forward_index', 'gas_reactant', 'reactants', 'rate_sites'),
            ('reverse_index', 'gas_product', 'products', 'sites_right'),
        ):
            slot = rule[direction]
            idx.append(-1 if slot is None else slot)
            factors = []
            if slot is not None:
                if rule[gas] is not None:
                    factors.append(gas_index[rule[gas]])
                for i, exponent in rule[side].items():
                    factors.extend([ng + i] * exponent)
                factors.extend([size] * rule[sites])
            terms.append(factors)
            bounds.append(max(1., total * scale) if rule[gas] is not None else 1.)
    columns = tuple(tuple(t[i] if i < len(t) else size + 1 for t in terms)
                    for i in range(max(map(len, terms))))

    def coefficients(k):
        return jnp.append(k[:slots], 0.)[jnp.asarray(idx)]

    def speeds(k):
        speed = jnp.ones(nr, k.dtype)
        if log_steps:
            speed = speed.at[jnp.asarray(log_steps)].set(jnp.exp(k[slots:]), unique_indices=True)
        return speed

    def risk(k, dt):
        # Estimate product roundoff on the unit site and gas inventory scales.
        # This chooses the arithmetic only. Both paths enforce the same gate.
        upper = coefficients(k) * jnp.asarray(bounds)
        gross = jnp.max(upper.reshape(nr, 2), axis=1) * speeds(k)
        return jnp.max(gross) * (dt / divisor) * max(beta, 1.) * jnp.finfo(k.dtype).eps >= tolerance

    def matrix(n):
        g = beta * jnp.asarray(gas_matrix, dtype=jnp.float64)
        w = jnp.concatenate((g, jnp.asarray(surface_matrix)))
        return jnp.broadcast_to(w, (n, size, nr)).at[0, :ng].set(0.)

    def lift(z0, w, x):
        y = _pair(z0)
        delta = _multiply(_pair(w), (x[0][:, None], x[1][:, None]))
        for i in range(nr):
            y = _add(y, (delta[0][..., i], delta[1][..., i]))
        return y

    def activities(z):
        one = jnp.ones_like(z[0][:, 0])
        free = _pair(one)
        for i in range(ng, size):
            free = _sub(free, (z[0][:, i], z[1][:, i]))
        mult = _pair(jnp.asarray(scale))
        if basis == 'mole_fraction':
            # Compute the reciprocal correction at working precision too.
            rem = _sub(_pair(jnp.asarray(1.)), _multiply(mult, _pair(jnp.asarray(total))))
            mult = _add(mult, _pair(rem[0] / total))
        gas = _multiply((z[0][:, :ng], z[1][:, :ng]), mult)
        return tuple(jnp.column_stack((g, row[:, ng:], v, u))
                     for g, row, v, u in zip(gas, z, free, _pair(one)))

    def rates(a, k, h):
        rate = _multiply(_pair(coefficients(k)), _pair(h))
        if not columns:
            rate = tuple(jnp.broadcast_to(y, (len(a[0]), len(idx))) for y in rate)
        for col in columns:
            rate = _multiply(rate, tuple(y[:, jnp.asarray(col)] for y in a))
        net = _sub(tuple(y[..., ::2] for y in rate), tuple(y[..., 1::2] for y in rate))
        return _multiply(net, _pair(speeds(k)))

    def derivatives(a, k, h):
        # Product rule by omission is regular even on an empty site or gas face.
        rows = jnp.diag(jnp.concatenate((jnp.full(ng, scale), jnp.ones(ns))))
        rows = jnp.vstack((rows, -jnp.sum(rows[ng:], axis=0), jnp.zeros(size)))
        p = jnp.ones((len(a), len(idx)), a.dtype)
        d = jnp.zeros((*p.shape, size), a.dtype)
        for col in columns:
            j = jnp.asarray(col)
            f = a[:, j]
            d = d * f[..., None] + p[..., None] * rows[j]
            p = p * f
        d = d * coefficients(k)[None, :, None]
        return (d[:, ::2] - d[:, 1::2]) * (h * speeds(k))[None, :, None], p

    def residual(z0, w, x, k, h):
        z = lift(z0, w, x)
        a = activities(z)
        f = _sub(x, rates(a, k, h))
        valid = (jnp.all(_nonnegative(z), axis=1) &
                 _nonnegative((a[0][:, size], a[1][:, size])) &
                 jnp.all(jnp.isfinite(a[0]) & jnp.isfinite(a[1]), axis=1))
        return f[0], a[0], valid

    def operator(a, k, h, w):
        d, monomial = derivatives(a, k, h)
        return jnp.eye(nr) - d @ w, d, monomial

    def rounded_export(z0, z, w, k, h):
        # Nearest rounding of every coordinate separately can destroy a
        # representable balance. Try one coordinate Newton correction on the
        # largest raw row, preserving the other coordinates. Accept the
        # rounding choice only if every original row and the domain pass.
        high = z[0]
        a = activities(_pair(high))
        f = _sub(_pair(high), lift(z0, w, rates(a, k, h)))[0]
        i = jnp.arange(len(z0))
        row = jnp.argmax(jnp.abs(f), axis=1)
        d, _ = derivatives(a[0], k, h)
        jac = jnp.eye(size)[row] - (w[i, row, None] @ d)[:, 0]
        col = jnp.argmax(jnp.abs(jac), axis=1)
        slope = jac[i, col]
        shift = -f[i, row] / jnp.where(slope != 0, slope, 1.)
        trial = high.at[i, col].add(shift)
        direct = _sub(_pair(trial), lift(z0, w, rates(activities(_pair(trial)), k, h)))[0]
        units = jnp.where(col < ng, total, 1.)
        take = (((i > 0) | (col >= ng)) & (jnp.abs(f[i, row]) > tolerance) &
                (jnp.abs(shift) <= jnp.finfo(high.dtype).eps * units) &
                jnp.all(jnp.abs(direct) <= tolerance, axis=1) &
                jax.vmap(domain, (0, 0, None))(trial[:, :ng], trial[:, ng:], k))
        # The low word retains the root before the transport handoff.
        export = jnp.where(take[:, None], trial, high)
        return export, z[1] + (high - export)

    @jax.custom_jvp
    def solve(z0, k, h):
        w = matrix(len(z0))
        zero = jnp.zeros((len(z0), nr), z0.dtype)
        x = _pair(zero)
        f, a, valid = residual(z0, w, x, k, h)
        # Aim between single-word and two-word roundoff. Only the physical
        # row tolerance below determines acceptance.
        target = min(tolerance, jnp.finfo(z0.dtype).eps ** 1.5)

        def active(f, ok):
            return ok & (jnp.max(jnp.abs(f), axis=1) > target)

        def more(state):
            j, _, f, _, ok = state
            return (j < iterations) & jnp.any(active(f, ok))

        def update(state):
            j, x, f, a, ok = state
            use = active(f, ok)
            op = operator(a, k, h, w)[0]
            delta = jnp.where(use[:, None], _solve(op, -f), 0.)

            def trial(step):
                proposed = _add(x, _pair(step[:, None] * delta))
                r, values, feasible = residual(z0, w, proposed, k, h)
                return proposed, r, values, feasible & jnp.all(jnp.isfinite(r), axis=1)

            def damp(carry):
                depth, step, (_, _, _, feasible) = carry
                step = jnp.where(feasible, step, .5 * step)
                return depth + 1, step, trial(step)

            step = jnp.ones(len(z0))
            _, _, (y, r, values, feasible) = jax.lax.while_loop(
                lambda c: (c[0] < 32) & jnp.any(~c[2][3] & use), damp, (0, step, trial(step)))
            return j + 1, y, r, values, ok & feasible & use

        _, x, _, _, _ = jax.lax.while_loop(more, update, (0, x, f, a, valid))
        z = rounded_export(z0, lift(z0, w, x), w, k, h)
        # Independently rebuild every physical balance using the final mass
        # action products, not the extents used to propose the state.
        root = _add(_pair(z[0]), _pair(z[1]))
        actual = rates(activities(root), k, h)
        raw = _sub(_sub(root, _pair(z0)), lift(jnp.zeros_like(z0), w, actual))
        return z[0], z[1], actual[0], raw[0]

    @solve.defjvp
    def solution_jvp(primals, tangents):
        z0, k, h = primals
        dz0, dk, dh = tangents
        out = solve(z0, k, h)
        high, low, x, raw = out
        w = matrix(len(z0))
        root = _add(_pair(high), _pair(low))
        op, d, p = operator(activities(root)[0], k, h, w)
        direct = p * coefficients(dk)[None, :]
        change = (direct[:, ::2] - direct[:, 1::2]) * (h * speeds(k))
        multiplier = jnp.zeros(nr)
        if log_steps:
            multiplier = multiplier.at[jnp.asarray(log_steps)].set(dk[slots:], unique_indices=True)
        rhs = change + x * (multiplier + dh / h) + (d @ dz0[..., None])[..., 0]
        dx = _solve(op, rhs)
        dz = dz0 + (w @ dx[..., None])[..., 0]
        return out, (dz, jnp.zeros_like(low), dx, jnp.zeros_like(raw))

    def correct(gas, theta, k, dt):
        z0 = jnp.concatenate((gas, theta), axis=1)
        z, low, x, raw = solve(z0, k, dt / divisor)
        end, surface = z[:, :ng], z[:, ng:]
        root = _add(_pair(z), _pair(low))
        a = activities(root)
        check = jax.vmap(domain, (0, 0, None))
        ok = ((dt > 0) & jnp.isfinite(dt) & jnp.all(check(gas, theta, k)) & jnp.all(check(end, surface, k)) &
              jnp.all(_nonnegative(root)) & jnp.all(jnp.isfinite(low)) &
              jnp.all(_nonnegative((a[0][:, size], a[1][:, size]))) &
              jnp.all(jnp.isfinite(x)) & jnp.all(jnp.abs(raw) <= tolerance))
        factor = jax.lax.stop_gradient(jnp.where(ok, 1., jnp.nan))
        empty = jnp.zeros((len(z), 0), z.dtype)
        return dict(gas=end*factor, surface=surface*factor, valid=ok, raw_residual=raw,
                    state_low=low*factor, kinetic_extent=x*factor, equilibrium_extent=empty,
                    gas_increment=beta*(x @ jnp.asarray(gas_matrix).T)*factor,
                    constraint_at_inventory_update=empty)

    return risk, correct
