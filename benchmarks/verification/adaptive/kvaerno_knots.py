"""A Runge--Kutta stage can sample future forcing beyond an endpoint.

For y' = exp(q) max(t - h, 0), y(0) = 0, the exact values at h and 2h
are 0 and exp(q) h²/2. One step of length h ending exactly at the knot
gives y(h) = exp(q) h² sum_i b_i max(c_i - 1, 0). Kvaerno5 has a stage
with c_i > 1 and a negative final weight. The second step integrates the
linear ramp exactly, carrying any first-step error forward.

Compare a single forcing table with restricting the first solve to its
constant segment. Interpolation holds the segment endpoint outside the
table. Restart at h with the linear segment, extended past 2h. This choice
preserves the specified forcing on both physical intervals. Other inputs
require their own extension and refinement checks. This example concerns
the forcing evaluation times only. It does not prove general positivity.

Run with Python and Diffrax 0.7.2. No input files are needed.
"""

import diffrax as dx
import jax
import jax.numpy as jnp
import numpy as np


def simulate(q, h):
    """Return the two endpoints with global and interval-local forcing."""
    times = h * jnp.array([0., 1., 3.])
    inlet = h * jnp.exp(q) * jnp.array([0., 0., 2.])

    def rhs(t, y, args):
        knots, values = args
        return jnp.interp(t, knots, values)

    def step(t0, y0, indices):
        result = dx.diffeqsolve(
            dx.ODETerm(rhs),
            dx.Kvaerno5(root_finder=dx.VeryChord(rtol=1e-12, atol=1e-14)),
            t0=t0, t1=t0 + h, dt0=h, y0=y0, args=(times[indices], inlet[indices]),
            max_steps=1, adjoint=dx.ForwardMode(), throw=False,
        )
        return jnp.where(result.result == dx.RESULTS.successful, result.ys[-1], jnp.nan)

    global_first = step(0., 0., slice(None))
    local_first = step(0., 0., slice(2))
    return jnp.array([
        [global_first, step(h, global_first, slice(None))],
        [local_first, step(h, local_first, slice(1, None))],
    ])


@jax.jit
def probe(q, h):
    # The log-slope derivative equals y at both fixed endpoints.
    y, tangent = jax.jvp(lambda p: simulate(p, h), (q,), (jnp.ones_like(q),))
    delta = 1.e-5
    fd = (simulate(q + delta, h) - simulate(q - delta, h)) / (2 * delta)
    return y, tangent, fd


def main():
    tableau = dx.Kvaerno5.tableau
    nodes = np.r_[0., tableau.c]
    coefficient = float(tableau.b_sol @ np.maximum(nodes - 1., 0.))
    print("Diffrax", dx.__version__, "largest stage node", nodes.max(),
          "normalized first-step error", coefficient)
    assert coefficient < 0.
    with jax.enable_x64(True):
        for h in (1., .5, .25, .125):
            y, tangent, fd = map(np.asarray, probe(0., h))
            expected = h**2 * np.array([[coefficient, .5 + coefficient], [0., .5]])
            np.testing.assert_allclose(y, expected, rtol=1.e-12, atol=1.e-14)
            np.testing.assert_allclose(tangent, expected, rtol=1.e-12, atol=1.e-14)
            np.testing.assert_allclose(fd, tangent, rtol=1.e-8, atol=1.e-12)
            assert y[0, 0] < 0. and y[1, 0] == 0.
            print(f"h={h:g} global={y[0]} local={y[1]} max |JVP-FD|={abs(tangent-fd).max():.3g}")


if __name__ == "__main__":
    main()
