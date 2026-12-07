"""Independent scalar-extent Radau check of the three-step E1 mechanism."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import expit

CASE = Path(__file__).resolve().parent
NU = np.array([-1.0, -0.5, 1.0])
ATOMS = np.array([[1.0, 0.0, 1.0], [1.0, 2.0, 2.0]])
STOICH = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1],
                   [-1, -2, 2], [1, 0, -1], [0, 2, -1]], dtype=float)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rates_and_balance(kinetics, pressure, theta):
    vac, co, oxygen = theta
    p_co, p_o2, p_co2 = pressure
    a, b, c, d, e, f = kinetics * [p_co, 1, p_o2, 1, 1, p_co2]
    gross = np.array([a * vac, b * co, c * vac**2, d * oxygen**2,
                      e * co * oxygen, f * vac**2])
    r1, r2, r3 = gross[::2] - gross[1::2]
    balance = np.array([r1 - r3, 2 * r2 - r3])
    scale = (gross[0] + gross[1] + gross[4] + gross[5],
             2 * (gross[2] + gross[3]) + gross[4] + gross[5])
    return r3, balance, balance / scale


def reduced_surface(kinetics, pressure):
    """Eliminate site closure and CO* balance; bracket the O* balance."""
    p_co, p_o2, p_co2 = pressure
    a, b, c, d, e, f = kinetics * [p_co, 1, p_o2, 1, 1, p_co2]

    def state(log_odds):
        oxygen, remaining = expit(log_odds), expit(-log_odds)
        den = b + e * oxygen
        linear = den + a
        remainder = remaining * den
        vacancy = 2 * remainder / (linear + math.sqrt(linear**2 + 4 * f * remainder))
        co = (a * vacancy + f * vacancy**2) / den
        return np.array([vacancy, co, oxygen])

    def oxygen_balance(log_odds):
        _, balance, _ = rates_and_balance(kinetics, pressure, state(log_odds))
        return balance[1]

    root = brentq(oxygen_balance, -80, 80, xtol=1e-13)
    return state(root)


def sampled_row(flow, pressure, kinetics):
    gas = flow / flow.sum()
    p = pressure * gas
    theta = reduced_surface(kinetics, p)
    r3, balance, scaled = rates_and_balance(kinetics, p, theta)
    return dict(gas=gas.tolist(), theta=theta.tolist(), flow=flow.tolist(),
                r3=float(r3), balance=balance.tolist(), scaled=scaled.tolist())


def repaired_radau(feed, grid, pressure, kinetics, rho):
    def flows(q):
        co_left = feed[0] * math.exp(-q)
        converted = -feed[0] * math.expm1(-q)
        return np.array([co_left, feed[1] - converted / 2, feed[2] + converted])

    def rhs(_, state):
        flow = flows(max(0, state[0]))
        p = pressure * flow / flow.sum()
        theta = reduced_surface(kinetics, p)
        r3, _, _ = rates_and_balance(kinetics, p, theta)
        return [rho * r3 / flow[0]]

    solution = solve_ivp(rhs, (0.0, grid[-1]), [0.0], method='Radau', t_eval=grid,
                         rtol=1e-10, atol=2e-12)
    if not solution.success or np.min(solution.y) < 0:
        raise RuntimeError(solution.message)
    return [sampled_row(flows(q), pressure, kinetics) for q in solution.y[0]]
