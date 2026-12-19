"""Synthetic full-state blocks, transpose fallbacks and a physical Radau trajectory."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from circx.core.solvers.gas_surface import GasSurfaceLayout


def _system(layout):
    """Construct the matrix by physical node, independently of the layout code."""
    rng = np.random.default_rng(891)
    n, g, s = layout.nodes, layout.gases, layout.surfaces
    coords = ([('gas', i) for i in range(1, n) for _ in range(g)]
              + [('site', i) for i in range(n) for _ in range(s)]) * layout.stages
    pattern = np.array([[i == j or a == b == 'gas' for a, i in coords] for b, j in coords])
    matrix = rng.normal(size=pattern.shape) * pattern + 8. * np.eye(len(coords))
    return matrix, rng.normal(size=(len(coords), 3))


@pytest.mark.parametrize('stages,surfaces,complex_system', [(1, 2, False), (3, 3, True)])
def test_full_gas_stencil_and_factored_transpose(stages, surfaces, complex_system):
    with jax.enable_x64(True):
        layout = GasSurfaceLayout(5, 2, surfaces).lift_stages(stages)
        a, b = _system(layout)
        if complex_system:
            a, b = a + .4j * a.T, b * (.7 - .9j)
        factors = jax.jit(layout.factor)(a)
        assert factors.structured
        for transpose in (False, True):
            apply = jax.jit(lambda data, x: layout.solve_factored_with_info(
                data, x, transpose=transpose))
            answer, info = apply(factors, b)
            assert info['structured'] and not info['dense_fallback']
            op = a.T if transpose else a
            np.testing.assert_allclose(answer, np.linalg.solve(op, b), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize('transpose', [False, True])
@pytest.mark.gradient
def test_off_pattern_matrix_derivatives_and_batched_fallback(transpose):
    with jax.enable_x64(True):
        layout = GasSurfaceLayout(4, 2, 2)
        a, b = _system(layout)
        # The inlet surface row has no gas coupling. Its derivative must
        # survive even though its value in the first matrix is exactly zero.
        da = np.zeros_like(a)
        da[6, 0] = .4
        w = np.arange(layout.size, dtype=float) / layout.size
        db = b[:, 1]

        def solve(m, r):
            return layout.solve(m, r, transpose=transpose)

        def check(m, r):
            x, dx = jax.jvp(solve, (m, r), (jnp.asarray(da), jnp.asarray(db)))
            dm, dr = jax.vjp(solve, m, r)[1](w)
            return x, dx, dm, dr, layout.solve_with_info(m, r)[1]['structured']

        matrices = np.stack([a, a + da])
        xs, dxs, dms, drs, used = jax.jit(jax.vmap(check, (0, None)))(matrices, b[:, 0])
        np.testing.assert_array_equal(used, [True, False])
        for i, m in enumerate(matrices):
            op, dop = (m.T, da.T) if transpose else (m, da)
            x = np.linalg.solve(op, b[:, 0])
            dx = np.linalg.solve(op, db - dop @ x)
            dr = np.linalg.solve(op.T, w)
            dm = -np.outer(dr, x)
            for value, ref in ((xs[i], x), (dxs[i], dx), (drs[i], dr),
                               (dms[i], dm.T if transpose else dm)):
                np.testing.assert_allclose(value, ref, atol=1e-12, rtol=1e-12)


def test_unsafe_local_pivot_and_overflow_recover_with_dense_solve():
    with jax.enable_x64(True):
        layout = GasSurfaceLayout(2, 1, 1)
        run = jax.jit(layout.solve_with_info)
        for d in (0., 2.e-8, .1):
            a = np.array([[1., 0., 1.], [0., 1., 0.], [1., 0., d]])
            # d=0 has a singular local block but an invertible full matrix.
            # d=.1 passes factor screening. Elimination overflows on this RHS.
            b = np.array([.432, .8, 2.e307 if d == .1 else 1.234])
            x, info = run(a, b)
            assert info['pattern_valid'] and info['dense_fallback']
            assert np.isfinite(x).all()
            np.testing.assert_allclose(x, np.linalg.solve(a, b), rtol=1e-13, atol=1e-14)


@pytest.mark.verification
def test_full_bed_radau_schur_and_dense_against_desorption():
    """No flow. A* desorbs to A or reacts to B. Inlet gas is prescribed."""
    from circx.mkm.reactors.qb_ode import build_integrator
    from circx.mkm.reactors.tcat_full import build_full_model
    from tests import _tcat_declared_fixture as case

    with jax.enable_x64(True):
        mech, bed, grid, ops = case.configuration()
        mech.equilibrated_steps = ()
        mech.n_slots = 3
        mech.steps[0].update(forward_index=1, reverse_index=2,
                             equilibrium_index=None, constraint=None)
        ops.update(superficial_velocity=0., dispersion=(0., 0.))
        model = build_full_model(mech, bed, grid, ops, velocity='frozen')
        layout = model.schur_layout()
        assert layout.size == model.state_size
        times = np.linspace(0., .1, 6)
        theta = np.array(case.OCCUPIED)
        gas = np.array(case.INITIAL_GAS)
        initial = model.pack(gas, theta)
        inlet = jnp.tile(jnp.array([.12, .025]), (len(times), 1))

        def run(q, structured):
            args = (jnp.array([.2, .0, .1]) * jnp.exp(q), times, inlet)
            rhs = lambda x: model.rhs(0., x, args)
            solve = build_integrator(
                rhs, jax.jacfwd(rhs), model.state_size, method='radau3', mode='embedded_radau',
                max_steps=64, saveat=times, step_times=times[1:], rtol=1.e-9, atol=1.e-11,
                stage_ad='implicit', stage_jacobian='blocks', controller_ad='frozen',
                newton_linear_layout=layout if structured else None,
                stage_linear_solve=layout.lift_stages(3).solve if structured else None,
                admissible=lambda t, x: model.admissible(t, x, args))
            result = solve(initial, 0., .1, .01)
            return result['ys'], result['finished']

        # The derivative with respect to a common log speed equals t * RHS.
        rate = .3 / case.CT
        cover = theta[None] * np.exp(-rate * times[:, None, None])
        dcover = -rate * times[:, None, None] * cover
        fractions = np.array([1./3., 2./3.]) * case.CT * case.RHO / case.EPS
        expected = np.concatenate(((gas + (theta[1:] - cover[:, 1:]) * fractions).reshape(6, -1),
                                   cover[..., 0]), axis=1)
        tangent = np.concatenate(((-dcover[:, 1:] * fractions).reshape(6, -1),
                                  dcover[..., 0]), axis=1)
        for structured in (False, True):
            def check(q):
                return jax.jvp(lambda p: run(p, structured), (q,), (1.,), has_aux=True)
            states, jvp, finished = jax.jit(check)(0.)
            assert finished
            np.testing.assert_allclose(states, expected, atol=1e-12, rtol=1e-11)
            np.testing.assert_allclose(jvp, tangent, atol=1e-12, rtol=1e-10)


def test_valid_layout_and_rhs_required():
    with pytest.raises(ValueError, match='inlet'):
        GasSurfaceLayout(1, 1, 1)
    layout = GasSurfaceLayout(2, 1, 1)
    with pytest.raises(ValueError, match='positive integer'):
        layout.lift_stages(True)
    with pytest.raises(ValueError, match='matrix shape'):
        layout.factor(jnp.eye(4))
    with pytest.raises(ValueError, match='rhs'):
        layout.solve(jnp.eye(3), jnp.ones(4))
