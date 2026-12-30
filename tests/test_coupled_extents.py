"""Physical balance and implicit derivatives on stiff synthetic inventory steps."""
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np

from tests.test_guarded_rates import adsorption
from tests.test_finite_inventory import compile_finite

jax.config.update("jax_enable_x64", True)


def test_high_turnover_balances_at_export_precision():
    mech, bed, grid, ops = adsorption()
    integrate, _ = compile_finite(mech, bed, grid, ops)
    assert integrate.contract["extent_correction"] == "turnover-screened-two-word"
    step = jax.jit(integrate.reaction_step)
    gas = jnp.tile(jnp.array([1., 0.]), (grid.n_nodes, 1))
    surface = jnp.zeros((grid.n_nodes, 1))
    h = Fraction(ops["dt"])
    beta = Fraction(bed.bulk_density_kg_per_m3 * bed.site_density_mol_per_kg / bed.void_fraction)
    forward = 2.**54 / float(h)
    for reverse in (0., forward):
        result = step(gas, surface, jnp.array([forward, reverse]))
        assert result["valid"]
        high = np.column_stack((result["gas"], result["surface"]))
        assert high[0, 0] == 1.
        assert np.max(abs(np.asarray(result["raw_residual"]))) <= 1.e-10
        for i, (x, dx) in enumerate(zip(high, np.asarray(result["state_low"]))):
            a, b, t = [Fraction(y) + Fraction(dy) for y, dy in zip(x, dx)]
            extent = h*(Fraction(forward)*a*(1-t) - Fraction(reverse)*t)
            assert a >= 0 and b == 0 and 0 <= t <= 1
            assert abs(t - extent) < 1.e-10
            assert abs(a - 1 + (beta*extent if i else 0)) < 1.e-10
            if i == 0:
                rounded = Fraction(x[2])
                assert abs(rounded - h*(Fraction(forward)*(1-rounded)
                                       - Fraction(reverse)*rounded)) >= .5
    # A zero gas activity gives a valid zero-rate face. A failed physical
    # initial state and a nonfinite rate must remain failures.
    k = jnp.array([forward, forward])
    assert step(gas*0., surface, k)["valid"]
    assert not step(gas, surface.at[1, 0].set(-1.e-15), k)["valid"]
    assert not step(gas, surface, k.at[1].set(jnp.inf))["valid"]


def test_fixed_ratio_and_affinity_at_prescribed_inlet():
    mech, bed, grid, ops = adsorption()
    integrate, _ = compile_finite(mech, bed, grid, ops, rate_precision="guarded",
                                  log_speed_steps=(0,))
    gas = jnp.tile(jnp.array([.5, 0.]), (grid.n_nodes, 1))
    surface = jnp.zeros((grid.n_nodes, 1))
    rate = 2.**25 / ops["dt"]

    def observable(x):
        k = jnp.stack((rate*jnp.exp(x[0]), rate, x[1]))
        return integrate.reaction_step(gas, surface, k)["surface"][0, 0]

    # At fixed gas the exact backward Euler state is F/(1+F+R).
    total = 1. + 1.5 * 2.**25
    y = 2.**24 / total
    expected = [y*(1-y), y/total]
    q = jnp.zeros(2)
    for transform in (jax.jacfwd, jax.grad):
        np.testing.assert_allclose(jax.jit(transform(observable))(q), expected,
                                   rtol=1.e-11, atol=0.)
