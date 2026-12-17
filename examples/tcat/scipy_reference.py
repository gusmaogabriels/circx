"""Check four synthetic bed trajectories against SciPy on the same grid."""

import numpy as np
from scipy.optimize import root
from tcat_kinetics import axial

from .bed_example.coox_scaling import compile_scaled_coox
from .run import experiment

mech, run = experiment()
bed = run.bed
T, P = run.temperature_K, run.conditions["pressure_Pa"]
grid = axial.AxialGrid(n_nodes=11, convection="upwind1", outlet="psu")
q = 110e-6 / 60  # ~110 sccm, m3/s
feed = {"CO": 0.045, "O2": 0.18, "CO2": 0.0}
ops = axial.build_operators(
    mech,
    bed,
    grid,
    temperature_K=T,
    pressure_Pa=P,
    feed_mol_frac=feed,
    total_flow_m3_s=q,
    dt=0.004,
    carrier="He",
    tracer="Ar",
    injector_fraction=0.5,
    injector_species="CO",
)
ct = ops["concentration_total"]
n = 200
inlet = np.zeros((n, 3))
inlet[:, 1] = 0.18 * ct  # O2 throughout
inlet[n // 2 :, 0] = 0.045 * ct  # CO step at the midpoint
theta0, c0 = axial.clean_bed(mech, grid)

cases = {
    "unit (all slots 1)": np.ones(mech.n_slots),
    "moderate": 10.0 ** np.array([1.1, -4.7, 1.1, -4.7, 5.8, 5.7, -18.1, 5.7, 11.5]),
}


integrate = compile_scaled_coox(mech, bed, grid, ops, flux_references=(12.0, 13.0, 5e5, 4e7))

Pcn, qcn, G = [np.asarray(ops[a]) for a in ("P_half", "q_half", "gradient")]
eps = bed.void_fraction
beta = bed.bulk_density_kg_per_m3 * bed.site_density_mol_per_kg / eps
h = ops["dt"]


def cn(c, feed):
    return np.column_stack([p @ column + q * f for p, q, column, f in zip(Pcn, qcn, c.T, feed)])


def reference(k, initial):
    gas = np.zeros((200, 10, 3))
    gas[0] = initial
    cov = np.zeros((200, 11, 4))
    u0 = ops["superficial_velocity"]
    rows = []
    for j, feed in enumerate(0.5 * (inlet[:-1] + inlet[1:]), 1):
        full = np.vstack([feed, cn(gas[j - 1], feed)])
        non = full @ np.array([2.0, 1.0, 1.0])
        inert = ct - non
        u = u0 * ct * ops["inert_feed_fraction"] / inert[1:]
        drift = (u - u0)[:, None] * (G @ full)
        dilation = full[1:] * (u * (G @ non) / inert[1:])[:, None]
        full[1:] -= h * (drift + dilation) / eps
        for node in range(11):
            g = full[node].copy()
            t = cov[j - 1, node]
            scale = beta if node else 0.0

            # Five original surface and extent variables, independent gas balance.
            def solve(x, result=False, g=g, scale=scale, t=t):
                a, b, o, d, xi = x
                v = 1 - a - b - o - d
                C = (g + scale * h * np.array([k[1] * a, k[3] * b, k[7] * d])) / (
                    1 + scale * h * v / ct * k[[0, 2, 8]]
                )
                if result:
                    return C
                r1 = h * (k[0] * C[0] / ct * v - k[1] * a)
                r2 = h * (k[2] * C[1] / ct * v - k[3] * b)
                r4 = h * (k[5] * a * o - k[6] * d * v)
                r5 = h * (k[7] * d - k[8] * C[2] / ct * v)
                return np.array(
                    [
                        a - t[0] - r1 + r4,
                        b - t[1] - r2 + xi,
                        o - t[2] - 2 * xi + r4,
                        d - t[3] - r4 + r5,
                        k[4] * b * v - o**2,
                    ]
                )

            sol = root(solve, np.r_[t, 0.0], tol=1e-12)
            rows.append(max(abs(sol.fun)))
            cov[j, node] = sol.x[:4]
            full[node] = solve(sol.x, True)
        gas[j] = cn(full[1:], feed)
    return gas, cov, max(rows)


for label, k in cases.items():
    for initial in (np.array(c0), np.broadcast_to(inlet[0], c0.shape)):
        C, S, R = integrate(k, inlet, theta0, initial)
        ref, theta, defect = reference(k, initial)
        err = max(abs(np.asarray(C) - ref).max() / ct, abs(np.asarray(S) - theta).max())
        print(
            label,
            initial[0],
            "worst circx",
            float(R),
            "scipy defect",
            defect,
            "field max err",
            err,
        )
        assert err < 1e-9 and defect < 1e-9 and R < 1e-10
