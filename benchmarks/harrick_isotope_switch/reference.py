"""Independent generating operator: CIRCX directional transfer plus integration in time."""

import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from circx.mkm.model import model
from circx.mkm.reactors.cstr_solver import ssitka_response
from model import (
    CHANNELS,
    GRID,
    IR_REFERENCE,
    MS_FRAGMENT,
    SITE_TIME,
    SPECIES,
    STOICH,
    TIMES,
    carbon_matrix,
    fraction,
    mean_signal,
    stationary,
)


def reference(p):
    gas, surf, k, r, fout, tau = map(np.asarray, stationary(p))
    mkm = model(jnp.asarray(STOICH))
    mkm.nobs = 3
    mkm.sps = SPECIES
    params = [jnp.log(k)]
    native_r = np.array(
        mkm.r(params, [jnp.asarray(np.r_[gas, surf]), jnp.float64(500.0)])
    )
    # Native R uses gas activities and coverages as its inventories. Its
    # reaction-only gas rows need site inventory / gas inventory for this cell.
    raw = ssitka_response(
        mkm,
        params,
        jnp.asarray(surf),
        jnp.asarray(gas),
        500.0,
        1e5,
        t_eval=jnp.array([0.0, 1.0]),
        tracer_element="C",
    )
    order = [0, 4, 2]
    a = np.array(raw["R"])[np.ix_(order, order)]
    gas_rows = [0, 2]
    a[gas_rows, :] *= SITE_TIME / (tau * fout)
    a[gas_rows, gas_rows] -= 1 / tau
    b = np.array([0.5 / (tau * fout * gas[0]), 0.0, 0.0])

    def rhs(t, y):
        return np.r_[a @ y[:3] + b, y[:3]]

    sol = solve_ivp(
        rhs,
        (0.0, float(TIMES[-1])),
        np.zeros(6),
        method="Radau",
        rtol=3e-11,
        atol=2e-13,
        dense_output=True,
    )
    assert sol.success

    def averaged(ts, delay, width):
        end = np.maximum(ts - delay, 0.0)
        begin = np.maximum(ts - delay - width, 0.0)
        return (sol.sol(end)[3:].T - sol.sol(begin)[3:].T) / width

    streams = []
    for name in CHANNELS:
        ts = np.array(GRID[name])
        if name.startswith("GC"):
            values = np.repeat(gas[0 if name == "GC_CO" else 2], len(ts))
        elif name.startswith("MS"):
            labeled = averaged(ts, p[4], 0.30)[:, [0, 2]] * gas[[0, 2]]
            values = labeled @ MS_FRAGMENT[0 if name == "MS29" else 1]
        elif name == "inert":

            def primitive(t):
                t = np.maximum(t, 0.0)
                return t + tau * np.expm1(-t / tau)

            values = (primitive(ts - p[4]) - primitive(ts - p[4] - 0.30)) / 0.30
        elif name == "IR_standard":
            values = np.repeat(np.exp(p[5]), len(ts))
        else:
            f = averaged(ts, 0.0, 4.0)[:, 1]
            values = (
                surf[1]
                * np.exp(p[5])
                * (
                    np.stack((1.0 - f, f), axis=1)
                    @ IR_REFERENCE[0 if name == "IR12" else 1]
                )
            )
        streams.append(values)
    signal = np.concatenate(streams)
    flow = np.r_[0.5, 0.5, 0.0] - fout * gas + SITE_TIME * (STOICH @ native_r)[:3]
    path = sol.sol(TIMES)[:3].T
    metrics = dict(
        gas_balance_max=float(abs(flow).max()),
        surface_balance_max=float(abs((STOICH @ native_r)[3:]).max()),
        directional_rate_error=float(abs(native_r - r).max()),
        carbon_matrix_error=float(abs(a - np.asarray(carbon_matrix(p))).max()),
        carbon_closure_error=float(abs(a @ np.ones(3) + b).max()),
        signal_comparison_max=float(abs(signal - np.asarray(mean_signal(p))).max()),
        path_comparison_max=float(
            abs(path - np.asarray(fraction(p, jnp.asarray(TIMES)))).max()
        ),
        fraction_min=float(path.min()),
        fraction_max=float(path.max()),
    )
    assert max(abs(metrics[n]) for n in list(metrics)[:7]) < 2e-8, metrics
    return signal, path, metrics
