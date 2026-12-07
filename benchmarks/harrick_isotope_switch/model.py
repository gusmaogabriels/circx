"""One isobaric, ideal-mixed CO oxidation cell at 500 K and 1 bar.

Gas flow is normalized to the inlet molar flow. Site inventory / inlet flow
is in seconds. Carbon is a passive label. No kinetic isotope effect.
"""

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

# CO, O2, CO2, vacancy, CO*, O*. Forward and reverse for each elementary step.
FORWARD = np.array(
    [[-1, 0, 0], [0, -1, 0], [0, 0, 1], [-1, -2, 2], [1, 0, -1], [0, 2, -1]]
)
STOICH = np.stack((FORWARD, -FORWARD), axis=2).reshape(6, 6)
SPECIES = ["CO_g", "O2_g", "CO2_g", "*_s", "CO*_s", "O*_s"]
SITE_TIME = 12.0
EQUILIBRIUM = 1e6
TRUE = np.array(
    [np.log(0.015), np.log(0.65 / 0.35), np.log(0.20 / 0.80), np.log(12.5), 1.6, 0.0]
)
BOUNDS = np.array(
    [
        [np.log(0.0001), np.log(1.0)],
        [-3.0, 2.75],
        [-3.4, 0.62],
        [np.log(5.0), np.log(24.0)],
        [0.2, 3.8],
        [np.log(0.65), np.log(1.4)],
    ]
)
LABELS = [
    "ln_kdes",
    "logit_CO_coverage",
    "logit_CO_conversion",
    "ln_gas_residence_s",
    "MS_delay_s",
    "ln_IR_gain",
]
MODES = ["GC", "GC+MS", "GC+IR", "GC+MS+IR"]
TIMES = np.linspace(0, 240, 241)


def stationary(p):
    """Three free chemical coordinates for a physical steady branch at one T."""
    kdes = jnp.exp(p[0])
    theta, conversion = jax.nn.sigmoid(p[1:3])
    tau = jnp.exp(p[3])
    extent = 0.5 * conversion
    fout = 1.0 - extent / 2
    gas = jnp.array([0.5 - extent, 0.5 - extent / 2, extent]) / fout
    vacancy = 0.65 * (1.0 - theta)
    oxygen = 1.0 - theta - vacancy
    surf = jnp.array([vacancy, theta, oxygen])
    v = extent / SITE_TIME
    k1f = (v + kdes * theta) / (gas[0] * vacancy)
    k2r = 0.1
    k2f = (v / 2 + k2r * oxygen**2) / (gas[1] * vacancy**2)
    k3eq = EQUILIBRIUM / ((k1f / kdes) * jnp.sqrt(k2f / k2r))
    k3r = v / (k3eq * theta * oxygen - gas[2] * vacancy**2)
    k = jnp.array([k1f, kdes, k2f, k2r, k3r * k3eq, k3r])
    x = jnp.concatenate((gas, surf))
    r = k * jnp.prod(x[:, None] ** jnp.maximum(-STOICH, 0), axis=0)
    return gas, surf, k, r, fout, tau


def carbon_matrix(p):
    gas, surf, _, rates, fout, tau = stationary(p)
    af, ar, _, _, bf, br = rates * SITE_TIME
    inventories = jnp.array(
        [tau * fout * gas[0], SITE_TIME * surf[1], tau * fout * gas[2]]
    )
    transfer = jnp.array(
        [
            [-af - fout * gas[0], ar, 0.0],
            [af, -ar - bf, br],
            [0.0, bf, -br - fout * gas[2]],
        ]
    )
    return transfer / inventories[:, None]


def modes(p):
    """Spectral projectors of the symmetrizable three-pool carbon balance."""
    a = carbon_matrix(p)
    edges = jnp.sqrt(jnp.diag(a, 1) * jnp.diag(a, -1))
    sym = jnp.diag(jnp.diag(a)) + jnp.diag(edges, 1) + jnp.diag(edges, -1)
    w = jnp.linalg.eigvalsh(sym)
    eye = jnp.eye(3)
    projectors = []
    for i in range(3):
        j, l = (i + 1) % 3, (i + 2) % 3
        projectors.append(
            (a - w[j] * eye)
            @ (a - w[l] * eye)
            @ jnp.ones(3)
            / ((w[i] - w[j]) * (w[i] - w[l]))
        )
    return w, jnp.stack(projectors)


def exponential_mean(t, width, w):
    """Average e^(w max(t,0)) over a trailing exposure; constant before switch."""
    left = t - width
    hi = jnp.maximum(t, 0.0)[..., None]
    lo = jnp.maximum(left, 0.0)[..., None]
    integral = jnp.exp(lo * w) * jnp.expm1((hi - lo) * w) / w
    before = jnp.clip(-left, 0.0, width)[..., None]
    return (integral + before) / width


def fraction(p, t):
    w, v = modes(p)
    return 1.0 - jnp.exp(jnp.maximum(t, 0.0)[..., None] * w) @ v


def observation_schedule():
    gc = np.array([2.0, 52.0, 117.0, 185.0, 240.0])
    ir = np.array([-1.0, 5.0, 13.0, 24.0, 39.0, 60.0, 85.0, 115.0, 152.0, 195.0, 240.0])
    ms = np.arange(0.7, 240.0, 4.0)
    blank = np.arange(-0.5, 70.0, 0.8)
    records = []
    for name, t, width, delay, sigma in [
        ("GC_CO", gc, 0.5, 0.6, 0.003),
        ("GC_CO2", gc, 0.5, 0.6, 0.002),
        ("MS29", ms, 0.30, None, 0.006),
        ("MS45", ms + 0.8, 0.30, None, 0.004),
        ("IR12", ir, 4.0, 0.0, 0.025),
        ("IR13", ir, 4.0, 0.0, 0.025),
        ("inert", blank, 0.30, None, 0.006),
        ("IR_standard", np.array([0.0]), 0.0, 0.0, 0.035),
    ]:
        records.extend((name, float(tt), width, delay, sigma) for tt in t)
    return records


RECORDS = observation_schedule()
CHANNELS = list(dict.fromkeys(row[0] for row in RECORDS))
GRID = {name: jnp.array([r[1] for r in RECORDS if r[0] == name]) for name in CHANNELS}
SIGMA = np.array([r[4] for r in RECORDS])
# Spectral coefficients for the two selected isotope-dependent band windows.
IR_REFERENCE = np.array([[1.0, 0.075], [0.055, 0.93]])
MS_FRAGMENT = np.array([[1.0, 0.12], [0.015, 0.88]])  # columns 13CO, 13CO2


def mean_signal(p):
    gas, surf, _, _, _, tau = stationary(p)
    w, v = modes(p)
    gain = jnp.exp(p[5])
    streams = []
    for name in CHANNELS:
        t = GRID[name]
        if name.startswith("GC"):
            values = jnp.full_like(t, gas[0 if name == "GC_CO" else 2])
        elif name.startswith("MS"):
            f = 1.0 - exponential_mean(t - p[4], 0.30, w) @ v
            i = 0 if name == "MS29" else 1
            values = (
                MS_FRAGMENT[i, 0] * gas[0] * f[:, 0]
                + MS_FRAGMENT[i, 1] * gas[2] * f[:, 2]
            )
        elif name == "inert":
            values = (
                1.0 - exponential_mean(t - p[4], 0.30, jnp.array([-1.0 / tau]))[:, 0]
            )
        elif name == "IR_standard":
            values = jnp.full_like(t, gain)
        else:
            labeled = (1.0 - exponential_mean(t, 4.0, w) @ v)[:, 1]
            i = 0 if name == "IR12" else 1
            values = (
                gain
                * surf[1]
                * (IR_REFERENCE[i, 0] * (1.0 - labeled) + IR_REFERENCE[i, 1] * labeled)
            )
        streams.append(values)
    return jnp.concatenate(streams)


def mask_for(mode):
    active = {"GC", "inert", "IR_standard"}
    if "MS" in mode:
        active.add("MS")
    if "IR" in mode:
        active.add("IR")
    return np.array([name in active or name[:2] in active for name, *_ in RECORDS])
