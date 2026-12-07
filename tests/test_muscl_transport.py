import dataclasses
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from circx.mkm.reactors.tcat_full import _muscl_faces, _native_transport


def _advect(nodes, kind, use_muscl=True):
    """Unit speed, translated compact profile, inflow and outflow untouched."""
    x = np.linspace(0., 1., nodes)
    dx = x[1]
    end = .2
    steps = int(np.ceil(end / (.35 * dx)))
    dt = end / steps

    def profile(position):
        if kind == "pulse":
            return ((position > .14) & (position < .36)).astype(float)
        phase = np.clip((position - .1) / .4, 0., 1.)
        return np.sin(np.pi * phase) ** 4

    y0 = jnp.asarray(profile(x))

    def rhs(c):
        face = _muscl_faces(c[:, None])[:, 0] if use_muscl else c
        return jnp.concatenate((jnp.zeros(1, dtype=c.dtype), (face[:-1] - face[1:]) / dx))

    def rk3(_, c):
        u = c + dt * rhs(c)
        v = .75 * c + .25 * (u + dt * rhs(u))
        return (c + 2. * (v + dt * rhs(v))) / 3.

    y = np.asarray(jax.lax.fori_loop(0, steps, rk3, y0))
    return dict(error=float(np.abs(y - profile(x - end)).sum() * dx),
                lo=float(y.min()), hi=float(y.max()), mass_change=float((y.sum() - y0.sum()) * dx))


def test_smooth_advection_and_discontinuous_pulse():
    with jax.experimental.enable_x64():
        smooth = [_advect(n, "smooth")["error"] for n in (41, 81, 161, 321)]
        order = np.log2(np.array(smooth[:-1]) / np.array(smooth[1:]))
        assert order[-1] > 1.80
        assert smooth[-1] < .20 * _advect(321, "smooth", use_muscl=False)["error"]
        pulse = _advect(161, "pulse")
        assert pulse["lo"] >= -1e-14
        assert pulse["hi"] <= 1. + 1e-14
        assert abs(pulse["mass_change"]) < 1e-12


def test_convex_mixture_and_zero_outgoing_interior_component():
    with jax.experimental.enable_x64():
        c = jnp.array([[.65, .05], [.30, .5], [0., .8], [.5, .25], [.6, .1]])
        face = np.asarray(_muscl_faces(c, jnp.array([1., 1.1]), 1.))
        assert face[2, 0] == 0.
        assert np.all(face >= 0.)
        assert np.all(1. - face @ np.array([1., 1.1]) > 0.)
        # The unbounded-by-total reconstruction would exhaust the inert at
        # node two: A grows, while B has a local extremum and a zero slope.
        c = jnp.array([[.1, .84], [.3, .65], [.6, .36], [.9, .05]])
        c = c.at[1, 1].set(.36)
        free = np.asarray(_muscl_faces(c))
        safe = np.asarray(_muscl_faces(c, jnp.ones(2), 1.))
        assert free[2].sum() > 1.
        np.testing.assert_allclose(safe[2].sum(), .98)


@dataclasses.dataclass
class _Grid:
    n_nodes: int
    convection: str = "upwind2"
    outlet: str = "convective"


def _variable_velocity_error(nodes):
    bed = SimpleNamespace(length_m=1., void_fraction=.5)
    grid = _Grid(nodes)
    x = np.linspace(0., 1., nodes)
    c = .2 * np.exp(x)
    operators = dict(concentration_total=1., superficial_velocity=.1,
                     inert_feed_fraction=.8, injector_fraction=1., injector_species=None,
                     void_fraction=bed.void_fraction, dispersion=(0.,),
                     gradient=np.zeros((nodes - 1, nodes)))
    transport = _native_transport(bed, grid, operators, ("A",), "psu-variable", muscl=True)
    dc = np.asarray(transport(0., x, 500., jnp.asarray(c)[:, None], (), ())["gas_rhs"])[:, 0]
    # u=.08/(1-c), and d(uc)/dx=.08*c/(1-c)^2.
    exact = -.08 / bed.void_fraction * c / (1. - c) ** 2
    return np.max(np.abs(dc[1:-1] - exact[2:-1]))


def test_smooth_variable_velocity_interior_is_second_order():
    with jax.experimental.enable_x64():
        errors = [_variable_velocity_error(n) for n in (21, 41, 81)]
        assert np.min(np.log2(np.array(errors[:-1]) / errors[1:])) > 1.8
