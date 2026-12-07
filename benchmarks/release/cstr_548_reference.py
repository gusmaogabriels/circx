"""Independent steady-state oracle for the enthalpy-only 548 K CSTR fixture.

The model inputs are shared with the solver regression. Rates, Jacobian and
stationary balances are computed here without importing CIRCX.
A full finite-rate pseudo-time continuation seeds a positive simultaneous
mpmath solve. The continuation is a seed generator, not an isobaric transient.
Run OPENBLAS_NUM_THREADS=1 python benchmarks/release/cstr_548_reference.py
from the repository root after installing the test dependencies.
"""
import json
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp


def reference():
    path = Path(__file__).resolve().parents[2] / "examples/validation/cstr_co2_548.json"
    fixture = json.loads(path.read_text())
    conditions = fixture["conditions"]
    pressure = conditions["pressure_bar"]
    temperature = conditions["temperature_K"]
    tau = conditions["inlet_volume_residence_time_s"]
    capacity = conditions["site_capacity"]
    matrix = np.asarray(fixture["stoichiometry"], dtype=int)
    reactants = [np.repeat(np.arange(len(row)), np.maximum(-row, 0)) for row in matrix.T]
    prefactor = np.asarray(fixture["prefactors"])
    energy = np.asarray(fixture["activation_kJ_per_mol"])
    kinetic_R = conditions["arrhenius_gas_constant_kJ_per_mol_K"]
    k = prefactor * np.exp(-energy / (kinetic_R * temperature))
    inlet = np.asarray(conditions["inlet_mole_weights"])
    inlet = inlet / inlet.sum() * pressure

    def source_factor(number):
        def value(name):
            return number(str(conditions[name]))
        catalyst = value("sites_per_g") * value("catalyst_g") / (value("avogadro_per_mol") * value("volume_m3"))
        return catalyst * value("ideal_gas_constant_J_per_mol_K") * value("temperature_K") / 100000

    beta = source_factor(float)

    def dynamics(_, state):
        flow = state[:5]
        activity = np.r_[flow / flow.sum() * pressure, state[5:]]
        rates = k * np.array([np.prod(activity[idx]) for idx in reactants])
        source = matrix[:, ::2] @ (rates[::2] - rates[1::2])
        return np.r_[(inlet - flow) / tau + beta * source[:5], source[5:]]

    def jacobian(_, state):
        flow = state[:5]
        activity = np.r_[flow / flow.sum() * pressure, state[5:]]
        dr = np.zeros((len(k), len(state)))
        for j, idx in enumerate(reactants):
            for position, species in enumerate(idx):
                dr[j, species] += k[j] * np.prod(activity[np.delete(idx, position)])
        jac = matrix @ dr
        jac[:, :5] = pressure / flow.sum() * (jac[:, :5] - (jac[:, :5] @ (flow / flow.sum()))[:, None])
        jac[:5] *= beta
        jac[np.arange(5), np.arange(5)] -= 1 / tau
        return jac

    def refine(state, precision):
        with mp.workdps(precision):
            k_mp = [mp.mpf(float(a)) * mp.exp(-mp.mpf(float(e)) / (mp.mpf(kinetic_R) * temperature))
                    for a, e in zip(prefactor, energy, strict=True)]
            factor = source_factor(mp.mpf)
            rows = [[(j, int(s)) for j, s in enumerate(row) if s] for row in matrix]

            def balances(*log_state):
                x = [mp.exp(v) for v in log_state]
                activity = [pressure * v / sum(x[:5]) for v in x[:5]] + x[5:]
                flux = [kj * mp.fprod(activity[i] for i in idx) for kj, idx in zip(k_mp, reactants)]
                production = [sum(s * flux[j] for j, s in row) for row in rows]
                gas = [(mp.mpf(float(inlet[i])) - x[i]) / tau + factor * production[i] for i in range(5)]
                return gas + [sum(x[5:]) - capacity] + production[6:]

            root = mp.findroot(balances, [mp.log(v) for v in state], solver="mdnewton",
                               maxsteps=35, tol=mp.power(10, -precision + 18))
            residual = balances(*root)
            result = [mp.exp(v) for v in root]
            print(f"  {precision} digits: max gas defect {mp.nstr(max(map(abs, residual[:5])), 5)},"
                  f" site defect {mp.nstr(abs(residual[5]), 5)},"
                  f" max independent surface defect {mp.nstr(max(map(abs, residual[6:])), 5)}")
            assert max(map(abs, residual)) < mp.power(10, -precision + 20)
            return result

    previous = None
    for label, theta in (("bare", np.eye(1, 18)[0]), ("uniform", np.ones(18) / 18)):
        print(f"{label} surface seed")
        state = np.r_[inlet, theta]
        for span in (1., 1e3, 1e6, 1e10):
            sol = solve_ivp(dynamics, (0, span), state, method="BDF", jac=jacobian,
                            rtol=3e-9, atol=[1e-12] * 5 + [1e-23] * 18)
            state = sol.y[:, -1]
            if not sol.success:
                print(f"  continuation stopped at {sol.t[-1]:.5g} of {span:g}: {sol.message}")
                break
        assert np.all(state > 0)
        coarse = refine(state, 50)
        fine = refine(coarse, 80)
        np.testing.assert_allclose(np.asarray(coarse, float), np.asarray(fine, float), rtol=1e-12, atol=0)
        if previous is not None:
            np.testing.assert_allclose(np.asarray(previous, float), np.asarray(fine, float), rtol=1e-12, atol=0)
        previous = fine
        outlet = np.asarray(fine[:5], float)
        partial_pressures = pressure * outlet / outlet.sum()
        # Read the cached regression targets only after the independent solve.
        cached = fixture["reference"]
        np.testing.assert_allclose(partial_pressures, cached["outlet_partial_pressures_bar"], rtol=1e-12, atol=0)
        np.testing.assert_allclose(np.asarray(fine[5:], float), cached["coverages"], rtol=1e-12, atol=0)
        print("  flow-equivalent outlet", outlet.tolist())
        print("  outlet partial pressures [bar]", partial_pressures.tolist())
        print("  coverages", [float(v) for v in fine[5:]])


if __name__ == "__main__":
    reference()
