"""Shomate-corrected rate constants for microkinetic models.

Computes TST rate constants using the supplied barriers and Shomate
coefficients for temperature-dependent enthalpy and entropy.

k(T) = (kBT/h) * exp(dS_act/R) * exp(-dH_act/(RT))

where dH_act = H_TS(T) - sum(H_reactants(T)) and dS_act = S_TS(T) - sum(S_reactants(T)),
with H and S from Shomate polynomials fitted to DFT vibrational frequencies.
"""

import json
import numpy as np


def _shomate_HS(coeffs, T):
    """Evaluate Shomate H(T) in kJ/mol and S(T) in J/(mol*K)."""
    A, B, C, D, E, F, G, H_ref = coeffs[:8]
    t = T / 1000.0
    H = A*t + B*t**2/2 + C*t**3/3 + D*t**4/4 - E/t + F - H_ref
    S = A*np.log(t) + B*t + C*t**2/2 + D*t**3/3 - E/(2*t**2) + G
    return H, S


def load_shomate_source(path):
    """Read a JSON mapping of species labels to Shomate coefficients."""
    with open(path) as f:
        return json.load(f)


def compute_logk_shomate(reactions, shomate_source, T, site_label='_Cu_111'):
    """Compute logk array with Shomate thermodynamic corrections.

    Args:
        reactions: list of dicts, each with:
            'reactants': list of species names (e.g. ['CO*', 'O*'])
            'products': list of species names (e.g. ['CO2*', '*'])
            'omega': BEP parameter (0=early TS, 1=late TS)
            'ts_name': transition state name (e.g. 'O-CO*') or None for non-activated
        shomate_source: dict from shomate_source.json
        T: temperature (K)
        site_label: surface site suffix (e.g. '_Cu_111')

    Returns:
        logk: (2*n_rxn,) array [logk_fwd_0, logk_rev_0, logk_fwd_1, ...]
    """
    kB = 1.380649e-23  # J/K
    h_planck = 6.62607e-34  # J*s
    R = 8.314  # J/(mol*K)
    kBT_h = kB * T / h_planck

    def _get_coeffs(sp):
        """Get Shomate coefficients for a species."""
        # Map: CO* -> CO*_Cu_111, CO2 -> CO2_g, * -> skip (zero energy)
        if sp == '*':
            return None
        if '*' in sp:
            key = sp.replace('*', '*' + site_label)
        else:
            key = sp + '_g'

        if key in shomate_source:
            return [shomate_source[key][c] for c in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']]
        return None

    def _sum_HS(species_list, T):
        """Sum H and S over a list of species."""
        H_total, S_total = 0.0, 0.0
        for sp in species_list:
            coeffs = _get_coeffs(sp)
            if coeffs is not None:
                H, S = _shomate_HS(coeffs, T)
                H_total += H
                S_total += S
        return H_total, S_total

    logk = []

    # Reference temperature for thermal corrections
    T_ref = 298.15

    for rxn in reactions:
        H_react_T, S_react_T = _sum_HS(rxn['reactants'], T)
        H_prod_T, S_prod_T = _sum_HS(rxn['products'], T)
        H_react_ref, _ = _sum_HS(rxn['reactants'], T_ref)
        H_prod_ref, _ = _sum_HS(rxn['products'], T_ref)
        omega = rxn.get('omega', 0.5)

        # DFT activation barrier (eV -> J/mol)
        Ea_eV = rxn.get('Ea', 0.0)
        dE_eV = rxn.get('dE', 0.0)
        Ea_f_J = Ea_eV * 96485.0
        Ea_r_J = max(Ea_eV - dE_eV, 0.0) * 96485.0

        if rxn.get('ts_name'):
            # TS Shomate = blend of reactant and product Shomate
            react_coeffs, prod_coeffs = [], []
            for sp in rxn['reactants']:
                c = _get_coeffs(sp)
                if c is not None:
                    react_coeffs.append(c)
            for sp in rxn['products']:
                c = _get_coeffs(sp)
                if c is not None:
                    prod_coeffs.append(c)

            r_sum = [sum(c[i] for c in react_coeffs) if react_coeffs else 0
                     for i in range(8)]
            p_sum = [sum(c[i] for c in prod_coeffs) if prod_coeffs else 0
                     for i in range(8)]

            ts_coeffs = [r_sum[i] * (1 - omega) + p_sum[i] * omega for i in range(8)]
            H_ts_T, S_ts_T = _shomate_HS(ts_coeffs, T)
            H_ts_ref, _ = _shomate_HS(ts_coeffs, T_ref)

            # Thermal correction: Cp integral from T_ref to T
            dH_thermal_f = (H_ts_T - H_ts_ref - (H_react_T - H_react_ref)) * 1000  # kJ -> J
            dH_thermal_r = (H_ts_T - H_ts_ref - (H_prod_T - H_prod_ref)) * 1000

            # Entropy difference at T
            dS_f = S_ts_T - S_react_T
            dS_r = S_ts_T - S_prod_T
        else:
            # Non-activated (adsorption): no thermal TS correction
            dH_thermal_f = 0.0
            dH_thermal_r = 0.0
            dS_f = 0.0
            dS_r = 0.0

        # Total: DFT barrier + thermal correction
        dH_f = Ea_f_J + dH_thermal_f
        dH_r = Ea_r_J + dH_thermal_r

        k_f = kBT_h * np.exp(dS_f / R) * np.exp(-max(dH_f, 0) / (R * T))
        k_r = kBT_h * np.exp(dS_r / R) * np.exp(-max(dH_r, 0) / (R * T))

        logk.extend([np.log(max(k_f, 1e-300)), np.log(max(k_r, 1e-300))])

    return np.array(logk)


# Pre-built Grabow reaction definitions
GRABOW_REACTIONS = [
    {'reactants': ['CO2'],        'products': ['CO2*'],       'omega': 1.0, 'ts_name': None, 'Ea': 0.00, 'dE': -0.08},
    {'reactants': ['H2'],         'products': ['H*', 'H*'],   'omega': 1.0, 'ts_name': None, 'Ea': 0.00, 'dE': -0.29},
    {'reactants': ['CO'],         'products': ['CO*'],        'omega': 1.0, 'ts_name': None, 'Ea': 0.00, 'dE': -0.86},
    {'reactants': ['H2O'],        'products': ['H2O*'],       'omega': 1.0, 'ts_name': None, 'Ea': 0.00, 'dE': -0.21},
    {'reactants': ['CH3OH'],      'products': ['CH3OH*'],     'omega': 1.0, 'ts_name': None, 'Ea': 0.00, 'dE': -0.28},
    {'reactants': ['CO*', 'O*'],  'products': ['CO2*', '*'],  'omega': 0.23, 'ts_name': 'O-CO*',    'Ea': 0.65, 'dE': -1.12},
    {'reactants': ['CO*', 'OH*'], 'products': ['COOH*', '*'], 'omega': 0.59, 'ts_name': 'CO-OH*',   'Ea': 0.56, 'dE': +0.14},
    {'reactants': ['COOH*', '*'], 'products': ['CO2*', 'H*'], 'omega': 0.33, 'ts_name': 'COO-H*',   'Ea': 1.23, 'dE': -0.55},
    {'reactants': ['H2O*', '*'],  'products': ['OH*', 'H*'],  'omega': 0.87, 'ts_name': 'H-OH*',    'Ea': 1.39, 'dE': +0.21},
    {'reactants': ['OH*', '*'],   'products': ['O*', 'H*'],   'omega': 0.91, 'ts_name': 'O-H*',     'Ea': 1.68, 'dE': +0.72},
    {'reactants': ['OH*', 'OH*'], 'products': ['H2O*', 'O*'], 'omega': 0.66, 'ts_name': 'OH-OH*',   'Ea': 0.61, 'dE': +0.51},
    {'reactants': ['CO2*', 'H*'], 'products': ['HCOO*', '*'], 'omega': 0.82, 'ts_name': 'H-COO*',   'Ea': 0.87, 'dE': -0.25},
    {'reactants': ['HCOO*', 'H*'],'products': ['HCOOH*', '*'],'omega': 0.68, 'ts_name': 'HCOO-H*',  'Ea': 0.91, 'dE': +0.23},
    {'reactants': ['HCOOH*','H*'],'products': ['CH3O2*', '*'],'omega': 0.30, 'ts_name': 'H-HCOOH*', 'Ea': 1.04, 'dE': +0.10},
    {'reactants': ['HCOO*', 'H*'],'products': ['H2CO2*', '*'],'omega': 0.33, 'ts_name': 'H-HCOO*',  'Ea': 1.59, 'dE': +0.87},
    {'reactants': ['H2CO2*','H*'],'products': ['CH3O2*', '*'],'omega': 0.58, 'ts_name': 'H-H2CO2*', 'Ea': 0.74, 'dE': -0.54},
    {'reactants': ['H2CO2*','*'], 'products': ['CH2O*', 'O*'],'omega': 1.00, 'ts_name': 'H2CO-O*',  'Ea': 0.91, 'dE': +0.91},
    {'reactants': ['CH3O2*','*'], 'products': ['CH2O*','OH*'],'omega': 1.00, 'ts_name': 'CH2O-OH*', 'Ea': 0.74, 'dE': +0.74},
    {'reactants': ['CH2O*', 'H*'],'products': ['CH3O*', '*'], 'omega': 0.21, 'ts_name': 'H-CH2O*',  'Ea': 0.24, 'dE': -1.02},
    {'reactants': ['CH3O*', 'H*'],'products': ['CH3OH*', '*'],'omega': 0.60, 'ts_name': 'CH3O-H*',  'Ea': 1.17, 'dE': -0.23},
    {'reactants': ['CO*', 'H*'],  'products': ['HCO*', '*'],  'omega': 0.68, 'ts_name': 'H-CO*',    'Ea': 0.99, 'dE': +0.78},
    {'reactants': ['HCO*', 'H*'], 'products': ['CH2O*', '*'], 'omega': 0.26, 'ts_name': 'H-HCO*',   'Ea': 0.47, 'dE': -0.40},
    {'reactants': ['HCO*', 'H*'], 'products': ['HCOH*', '*'], 'omega': 0.54, 'ts_name': 'HCO-H*',   'Ea': 0.91, 'dE': +0.09},
    {'reactants': ['HCOH*', 'H*'],'products': ['CH2OH*', '*'],'omega': 0.40, 'ts_name': 'H-HCOH*',  'Ea': 0.47, 'dE': -0.55},
    {'reactants': ['CH2OH*','H*'],'products': ['CH3OH*', '*'],'omega': 0.32, 'ts_name': 'H-CH2OH*', 'Ea': 0.51, 'dE': -1.19},
]
