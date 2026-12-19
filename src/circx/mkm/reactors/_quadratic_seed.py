"""Optional post-continuation proposal for stiff surface reactions.

The quadratic correction models one reaction at a time. All trial scores use
the complete reduced residual. The caller independently certifies the coupled
gas and coverage equations at the original time step.
"""
import jax
import jax.numpy as jnp

from ._dissociation import _free_sites


def surface_pairs(steps):
    """List pure surface monomials of degree two, counting the vacancy."""
    terms = []
    for i, step in enumerate(steps):
        if step['gas_reactant'] is not None or step['gas_product'] is not None:
            continue
        for side, sites, slot, sign in (
            ('reactants', 'rate_sites', 'forward_index', 1),
            ('products', 'sites_right', 'reverse_index', -1),
        ):
            if step[slot] is None or sum(step[side].values()) + step[sites] != 2:
                continue
            indices = [a for a, n in step[side].items() for _ in range(n)]
            indices.extend([-1] * step[sites])
            terms.append((i, step[slot], sign, *indices))
    return tuple(terms)


def retry_seed(residual, initial, previous, failed, k, h, stoich, terms, bounds, speeds):
    """Always prefer a certified existing proposal. Never change the clock."""
    col, slot, sign, left, right = map(jnp.asarray, zip(*terms))
    weights = h * k[slot] * sign
    if speeds is not None:
        weights = weights * speeds(k)[col]

    def quadratic(u, v):
        u = jnp.append(u, -u.sum())
        v = jnp.append(v, -v.sum())
        return jnp.zeros(stoich.shape[1], initial.dtype).at[col].add(
            weights * u[left] * v[right])

    def score(z):
        norm = jnp.max(jnp.abs(residual(z) / bounds))
        good = (jnp.all(z >= 0) & (_free_sites(z) >= 0)
                & jnp.all(jnp.isfinite(z)) & jnp.isfinite(norm))
        return jnp.where(good, norm, jnp.inf)

    def improve(state):
        count, x, _ = state
        jac = jax.jacfwd(residual)(x)
        d = jnp.linalg.solve(jac, -residual(x))
        q = quadratic(d, d)
        i = jnp.argmax(jnp.abs(q) * jnp.max(jnp.abs(stoich), axis=0))
        # With w = -J^{-1} S_i, cancel t + Q_i(d+tw, d+tw).
        w = jnp.linalg.solve(jac, -stoich[:, i])
        a = quadratic(w, w)[i]
        b = 1 + quadratic(w, d)[i] + quadratic(d, w)[i]
        c = q[i]
        scale = jnp.max(jnp.abs(jnp.stack((a, b, c))))
        a, b, c = jnp.stack((a, b, c)) / jnp.where(scale > 0, scale, 1.)
        disc = b*b - 4*a*c
        r = -.5 * (b + jnp.copysign(jnp.sqrt(jnp.maximum(disc, 0.)), b))
        small = c / jnp.where(r != 0, r, 1.)
        large = r / jnp.where(a != 0, a, 1.)
        curved = (c != 0) & (disc >= 0) & jnp.isfinite(scale) & (r != 0)
        trials = jnp.stack((x+d, x+d+small*w, x+d+large*w))
        enabled = jnp.stack((True, curved, curved & (a != 0)))
        errors = jnp.where(enabled, jax.vmap(score)(trials), jnp.inf)
        good = errors <= 1
        # Newton wins ties. Veto separated acceptable candidates locally.
        choice = jnp.where(good.any(), jnp.argmax(good), jnp.argmin(errors))
        separated = jnp.max(jnp.abs(trials - trials[choice]), axis=1) > 1e-10
        ambiguous = jnp.any(good & separated)
        old = score(x)
        accept = (errors[choice] < old) & ~ambiguous
        return (jnp.where(accept, count + 1, 12),
                jnp.where(accept, trials[choice], x),
                jnp.where(ambiguous, jnp.inf, jnp.minimum(old, errors[choice])))

    # With vmap a conditional may execute both arms. A zero-trip loop avoids
    # running extra Newton solves when every ordinary proposal succeeded.
    retry = failed & ~(score(previous) <= 1)
    first = jnp.where(retry, initial, previous)
    _, trial, error = jax.lax.while_loop(
        lambda s: (s[0] < 12) & (s[2] > .01), improve,
        (jnp.where(retry, 0, 12), first, jnp.asarray(jnp.inf, initial.dtype)))
    return jnp.where(retry, jnp.where(error <= 1, trial, jnp.full_like(trial, jnp.nan)),
                     previous)
