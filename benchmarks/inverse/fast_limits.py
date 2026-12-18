"""When are partial equilibrium and pseudo-steady state exact or measurable?"""

import jax
import jax.numpy as jnp
import numpy as np

import circx as cx


def response(qe, reduced, prepared, n):
    # Time is in units of the observation duration T, amount in total feed.
    # x = lambda*T. Each transient starts on its algebraic constraint.
    def rates(t, y, x):
        if qe:
            return x * y[:1] / 2, x * y[1:] / 2
        return x * y[:1], jnp.zeros(1)

    def feed(t, y, x):
        if qe:
            return jnp.array([0.5, 0.5]) if prepared else jnp.array([1.0, 0.0])
        return jnp.array([1.0 if prepared else 2 * t, 0.0])

    # The constant-feed PSSH control uses x=1 and I(0)=1/x.
    initial = jnp.array([float(prepared and not qe), 0.0])
    part = cx.chemical_dae(
        [[-1.0], [1.0]],
        rates,
        initial,
        transport=feed,
        equilibrium_reactions=(0,) if reduced and qe else (),
        pssh_species=(0,) if reduced and not qe else (),
    )
    method = cx.BackwardEuler(root_atol=1e-12, root_rtol=1e-12, constraint_atol=1e-10)

    @jax.jit
    def solve(x):
        run = cx.simulate(part.problem, x, grid=jnp.linspace(0.0, 1.0, n + 1), method=method)
        return part.species_states(run.states), run.success

    return solve


def transient_gap(qe, x, n=None):
    # Closed form for reduced minus finite B (QE) or P (PSSH).
    # With backward Euler the relaxation factor is (1+x/n)**(-n).
    lost = -np.expm1(-x if n is None else -n * np.log1p(x / n))
    return lost / (2 * x) if qe else 2 * (1 - lost / x) / x


def main():
    jax.config.update("jax_enable_x64", True)
    print("mode   lambda*T   exact gap   BE gap   noise SD   gap in SD   decision")
    for qe in (True, False):
        label = "QE" if qe else "PSSH"
        controls = [response(qe, r, True, 32)(1.0) for r in (False, True)]
        for states, valid in controls:
            assert valid
            np.testing.assert_allclose(states, controls[0][0], rtol=0, atol=1e-10)
        print(label, "prepared trajectory agrees at every time")
        for n in (128, 512):
            full, reduced = (response(qe, r, False, n) for r in (False, True))
            for x in (1.0, 10.0, 100.0, 1000.0):
                y, ok = full(x)
                z, valid = reduced(x)
                assert ok and valid and np.isfinite([y, z]).all()
                assert min(y.min(), z.min()) >= -1e-10
                t = np.arange(n + 1) / n
                inventory = t if qe else t * (t + 1 / n)
                np.testing.assert_allclose(y.sum(axis=1), inventory, atol=1e-10, rtol=0)
                np.testing.assert_allclose(
                    z.sum(axis=1) if qe else z[:, 1], inventory, atol=1e-10, rtol=0
                )
                gap = float(z[-1, 1] - y[-1, 1])
                exact = transient_gap(qe, x)
                np.testing.assert_allclose(gap, transient_gap(qe, x, n), atol=1e-10, rtol=0)
                for sd in (0.01, 0.0001):
                    passes = exact <= 0.25 * sd
                    assert (gap <= 0.25 * sd) == passes
                    assert passes == (x == 1000.0 and sd == 0.01)
                    if n == 512:
                        print(
                            f"{label:5} {x:9.0f} {exact:11.6g} {gap:9.6g} {sd:10g} {exact / sd:10.4f}",
                            "pass" if passes else "retain",
                        )


if __name__ == "__main__":
    main()
