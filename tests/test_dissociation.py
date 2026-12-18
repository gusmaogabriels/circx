"""Synthetic B + * ⇌ P and P + * ⇌ Y + Z with independent analytic checks."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.mkm.reactors.tcat_declared import compile_axial_integrator
from tests import _tcat_declared_fixture as fixture

jax.config.update("jax_enable_x64", True)


def configuration(reverse=False):
    m, bed, grid, ops = fixture.configuration(activity_basis="mole_fraction")
    ops["dispersion"] = fixture.DISPERSION
    m.adsorbates = ("Y", "Z", "P")
    m.n_slots = 3
    m.equilibrated_steps = (0,)
    left, right = {2: 1}, {0: 1, 1: 1}
    eq = dict(m.steps[0], reactants=right if reverse else left,
              products=left if reverse else right, gas_reactant=None,
              sites_left=int(not reverse), sites_right=int(reverse),
              rate_sites=int(not reverse), equilibrium_index=0)
    ads = dict(m.steps[0], gas_reactant="B", products=left, forward_index=1,
               reverse_index=2, constraint=None, equilibrium_index=None)
    m.steps = (eq, ads)
    return m, bed, grid, ops


def inputs():
    k = jnp.array([3., 2., .4])
    inlet = jnp.tile(jnp.array([0., .18 * fixture.TOTAL]), (5, 1))
    return k, inlet, jnp.zeros((4, 3)), jnp.zeros((3, 2))


@pytest.mark.parametrize("reverse", [False, True])
def test_two_fragments_and_finite_balance(reverse):
    solve, _ = compile_axial_integrator(*configuration(reverse), rate_basis="per-site")
    assert solve.contract["gas_mode"] == "finite-interior"
    k, inlet, theta, _ = inputs()
    if reverse:
        k = k.at[0].set(1 / k[0])
    c = inlet[:4]
    state = jax.jit(solve.reaction_step)(c, theta, k)
    assert state["valid"]
    # Prescribed gas at the inlet. z is the fragment to vacancy ratio.
    a = fixture.DT * 2 * .18
    d = (1 + fixture.DT * .4) / 3
    z = 2 * a / (1 + math.sqrt(1 + 4 * a * d))
    predicted = np.array([z, z, z*z/3]) / (1 + 2*z + z*z/3)
    np.testing.assert_allclose(state["surface"][0], predicted, atol=1e-14, rtol=0)
    beta = fixture.RHO * fixture.CT / fixture.EPS
    y, z, p = state["surface"][1:].T
    np.testing.assert_allclose(y, z, atol=1e-14)
    np.testing.assert_allclose(state["gas"][1:, 1] - c[1:, 1] + beta*(p+y), 0, atol=1e-14)
    assert jnp.all(y > 0)


def test_saturated_parent_and_failure_guards():
    solve, _ = compile_axial_integrator(*configuration(), rate_basis="per-site")
    k, inlet, theta, empty = inputs()
    saturated = theta.at[:, 2].set(1.)
    gas, surface, error = solve(k, inlet, saturated, empty)
    assert error <= 1e-10 and gas.min() >= 0 and surface.min() >= 0
    assert surface[1].sum(-1).max() < 1
    assert jnp.isinf(solve(k.at[0].set(0), inlet, theta, empty)[2])
    assert jnp.isinf(solve(k, -inlet, theta, empty)[2])
    zero, _ = compile_axial_integrator(*configuration(), iterations=0)
    assert jnp.isinf(zero(k, inlet, theta, empty)[2])


def test_switched_gradient():
    _, outlet = compile_axial_integrator(*configuration(), rate_basis="per-site")
    k, inlet, theta, start = inputs()
    inlet = inlet.at[3:, 1].multiply(.25)

    def observation(x):
        return outlet(k.at[1].multiply(jnp.exp(x)), inlet, theta, start, "B")[-1]

    h = 1e-4
    fd = (observation(h) - observation(-h)) / (2*h)
    assert abs(fd) > 1e-12
    np.testing.assert_allclose(jax.jit(jax.grad(observation))(0.), fd, rtol=1e-5, atol=1e-15)


def test_explicit_scheme_and_data_contract():
    args = configuration()
    legacy, _ = compile_axial_integrator(*args, scheme="cn")
    assert legacy.contract["gas_mode"] == "prescribed"
    for count in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="transport_substeps"):
            compile_axial_integrator(*args, transport_substeps=count)
    for bad in ((1.,), (-1., 1.), (1., math.nan)):
        args[-1]["dispersion"] = bad
        with pytest.raises(ValueError, match="dispersion"):
            compile_axial_integrator(*args)
    with pytest.raises(ValueError, match="inventory"):
        compile_axial_integrator(*fixture.configuration(), scheme="inventory")


def switch_configuration(stencil):
    m, bed, grid, ops = fixture.configuration(activity_basis="mole_fraction")
    m.gas = ("CO", "O2", "CO2")
    m.adsorbates = ("CO*", "O2*", "O*", "CO2*")
    m.n_slots = 9
    m.equilibrated_steps = (2,)
    template = m.steps[0]

    def adsorb(name, index):
        return dict(template, gas_reactant=name, products={index: 1}, constraint=None,
                    equilibrium_index=None, forward_index=2*index, reverse_index=2*index+1)

    def convert(left, right, slot, gas=None):
        return dict(template, gas_reactant=None, gas_product=gas, reactants=left, products=right,
                    rate_sites=0, sites_left=0, sites_right=1, constraint=None,
                    equilibrium_index=None, forward_index=slot, reverse_index=slot+1)

    m.steps = (adsorb("CO", 0), adsorb("O2", 1),
               dict(template, gas_reactant=None, reactants={1: 1}, products={2: 2},
                    equilibrium_index=4),
               convert({0: 1, 2: 1}, {3: 1}, 5), convert({3: 1}, {}, 7, "CO2"))
    grid.n_nodes, grid.convection = 11, stencil
    grid.spacing = lambda length: length / 10
    bed.length_m, bed.void_fraction = .010, .85
    bed.site_density_mol_per_kg, bed.bulk_density_kg_per_m3 = .0117, 41.8553433509258
    total = 29.823316841002097
    # The inventory solver uses the physical coefficients, never dense CN matrices.
    ops.update(species=m.gas, void_fraction=.85, temperature_K=433.15, dt=.004,
               concentration_total=total, superficial_velocity=.153469592286728,
               inert_feed_fraction=.73, injector_species="CO", injector_fraction=.5,
               dispersion=(8.69545416e-5, 1.13113184e-4, 6.86836174e-5),
               P_half=np.zeros((3, 10, 10)), q_half=np.zeros((3, 10)), gradient=np.zeros((10, 11)))
    return m, bed, grid, ops


@pytest.mark.parametrize("stencil", ["upwind1", "centred", "upwind2"])
def test_clean_and_prefilled_switch(stencil):
    """Five-step synthetic switch from issue #5 with fast product readsorption."""
    m, bed, grid, ops = switch_configuration(stencil)
    total = ops["concentration_total"]
    solve, _ = compile_axial_integrator(m, bed, grid, ops, rate_basis="per-site")
    assert solve.contract["transport"] == "smooth_" + stencil
    inlet = jnp.zeros((200, 3)).at[:, 1].set(.18 * total).at[100:, 0].set(.045 * total)
    moderate = 10.**jnp.array([1.1, -4.7, 1.1, -4.7, 5.8, 5.7, -18.1, 5.7, 11.5])
    theta = jnp.zeros((11, 4))
    for k in (jnp.ones(9), moderate):
        for start in (jnp.zeros((10, 3)), jnp.tile(inlet[0], (10, 1))):
            gas, surface, err, diag = solve.with_diagnostics(k, inlet, theta, start)
            assert diag["trajectory_valid"] and err <= 1e-10
            for name in ("first_transport_domain", "second_transport_domain", "local_root_valid",
                         "reaction_inventory_domain", "endpoint_qe_within_bounds", "endpoint_domain"):
                assert diag[name].all(), name
            np.testing.assert_array_equal(gas[0], start)
            np.testing.assert_array_equal(surface[0], theta)
            assert gas[99, -1, 0] == 0 and gas[-1, -1, 0] > 0
            assert gas[1, 0, 1] > 0 and surface[1, 0, 2] > 0


def test_zero_coverage_roundoff_in_newton_proposal():
    from circx.mkm.reactors._dissociation import _coverage_seed

    # At (0, 1) the full Newton proposal is (-eps, 2). Damping alone
    # cannot reach the exact nonnegative root (0, 2).
    eps = jnp.finfo(jnp.float64).eps

    def solve(offset):
        def residual(x):
            return jnp.array([x[0] - eps * (x[1] - 2)**2 + offset, x[1] - 2])

        return _coverage_seed(residual, jnp.array([0., 1.]), jnp.full(2, 1e-12), 1, 40)

    valid, invalid = jax.jit(jax.vmap(solve))(jnp.array([0., 1e-4]))
    np.testing.assert_array_equal(valid, [0., 2.])
    assert jnp.isnan(invalid).all()


def test_refined_clean_start_keeps_physical_gates():
    args = switch_configuration("upwind2")
    k = 10.**jnp.array([1., -4., 6., -4., 8., 6., -15., 4., 10.])
    inlet = jnp.zeros((17, 3)).at[:, 1].set(.18*args[-1]["concentration_total"])
    state = (jnp.zeros((11, 4)), jnp.zeros((10, 3)))
    plain, _ = compile_axial_integrator(*args, rate_basis="per-site")
    coarse = plain.with_diagnostics(k, inlet, *state)
    assert not coarse[3]["local_root_valid"].all() and jnp.isinf(coarse[2])
    solve, _ = compile_axial_integrator(*args, rate_basis="per-site", startup_refinement=(24, 8))
    gas, surface, worst, details = solve.with_diagnostics(k, inlet, *state)
    assert details["trajectory_valid"] and details["endpoint_domain"].all()
    assert details["local_root_valid"].shape == (16,)
    assert details["local_residual"].max() == worst <= 1.e-10
    assert gas.min() >= 0 and surface.min() >= 0
    assert jnp.isinf(solve(k, -inlet, *state)[2])


def test_startup_matches_separate_fine_prefix_and_coarse_restart():
    m, bed, grid, ops = configuration()
    k, inlet, theta, empty = inputs()
    inlet = inlet.at[1:3, 1].multiply(.5)
    options = dict(rate_basis="per-site", transport_substeps=2)

    def make(**kwargs):
        return compile_axial_integrator(m, bed, grid, ops, **options, **kwargs)

    solve, out = make(startup_refinement=(2, 2))
    coarse, _ = make()
    fine, _ = compile_axial_integrator(m, bed, grid, dict(ops, dt=ops["dt"]/2), **options)
    times = jnp.array([0., .5, 1., 1.5, 2.])
    supply = jax.vmap(lambda v: jnp.interp(times, jnp.arange(3), v), in_axes=1,
                      out_axes=1)(inlet[:3])
    first = fine(k, supply, theta, empty)
    rest = coarse(k, inlet[2:], first[1][-1], first[0][-1])
    gas, surface, err = solve(k, inlet, theta, empty)
    assert max(err, first[2], rest[2]) <= 1.e-10
    for i, field in enumerate((gas, surface)):
        np.testing.assert_allclose(field, jnp.concatenate((first[i][:4:2], rest[i])), atol=1.e-13)
    last, worst = out.with_certificate(k, inlet, theta, empty)
    assert worst <= 1.e-10
    np.testing.assert_allclose(last, gas[:, -1], atol=1.e-13)
    assert solve(k, inlet[:1], theta, empty)[2] == 0.

    def reading(x):
        return out(k.at[1].multiply(jnp.exp(x)), inlet, theta, empty, "B")[-1]

    fd = (reading(1.e-4) - reading(-1.e-4))/2.e-4
    assert abs(fd) > 1.e-12
    np.testing.assert_allclose([jax.grad(reading)(0.), jax.jvp(reading, (0.,), (1.,))[1]],
                               fd, rtol=2.e-5, atol=1.e-15)


def test_startup_contract():
    for invalid in ((0, 2), (True, 2), (1, 1), (1, 2.5), (2,), 2):
        with pytest.raises(ValueError, match="startup_refinement"):
            compile_axial_integrator(*configuration(), startup_refinement=invalid)
    with pytest.raises(ValueError, match="startup_refinement"):
        compile_axial_integrator(*configuration(), scheme="cn", startup_refinement=(2, 4))
    with pytest.raises(ValueError, match="startup_seed"):
        compile_axial_integrator(*configuration(), startup_seed=True)
    for target in (0., .86, np.nan):
        with pytest.raises(ValueError, match="transport_target"):
            compile_axial_integrator(*configuration(), transport_target=target)
    with pytest.raises(ValueError, match="transport_target"):
        compile_axial_integrator(*configuration(), transport_target=.5, transport_substeps=2)
