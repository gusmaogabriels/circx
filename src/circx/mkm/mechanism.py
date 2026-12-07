"""Mechanism builder: construct MKM from elementary reactions via SVD.

Parses reaction strings from a data source (e.g. data_source.json),
builds the stoichiometric matrix M, validates via SVD, computes
formation energies, and generates rate constants.

Supports incremental mechanism building: start with a backbone
(e.g. Grabow MeOH), then add reactions one-by-one and validate
that each addition is consistent with the existing mechanism.

Usage:
    from circx.mkm.mechanism import Mechanism

    mech = Mechanism.from_json('data_source.json', metal='Cu', facet='111',
                               ref='ref-Grabow2011:10.1021/cs200055d')
    mech.info()
    mech.add_reaction(52)   # add R52 from the pool
    mech.validate()         # SVD check
    M, logk, labels = mech.build(T=593.0)
"""

import re
import json
import numpy as np
from numpy.linalg import svd


def _parse_reaction(rxn_str):
    """Parse 'A + 2B -> C + D' into {species: stoich_coeff}."""
    def _parse_side(s):
        result = {}
        for term in s.split('+'):
            term = term.strip()
            m = re.match(r'^(\d*)(.+)$', term)
            if m:
                coeff = int(m.group(1)) if m.group(1) else 1
                sp = m.group(2).strip()
                result[sp] = result.get(sp, 0) + coeff
        return result

    parts = rxn_str.split('->')
    reactants = _parse_side(parts[0])
    products = _parse_side(parts[1])
    return reactants, products


def _clean_species(sp):
    """Strip site label: CO*_Cu_111 -> CO*."""
    return re.sub(r'_[A-Z][a-z]*_\d+', '', sp)


def _count_atoms(sp):
    """Parse species string into atom counts. '*' counts as an element.

    Examples:
        CO2_g  -> {'C': 1, 'O': 2}
        CH3OH* -> {'C': 1, 'H': 4, 'O': 1, '*': 1}
        H*     -> {'H': 1, '*': 1}
        2H*    -> {'H': 2, '*': 2}  (but this is stoich, not species)
        *      -> {'*': 1}
    """
    # Strip _g suffix
    s = re.sub(r'_g$', '', sp)

    counts = {}
    if '*' in s:
        counts['*'] = 1
        s = s.replace('*', '')

    # Parse element+count pairs: C, O2, CH3, etc.
    for match in re.finditer(r'([A-Z][a-z]?)(\d*)', s):
        elem = match.group(1)
        n = int(match.group(2)) if match.group(2) else 1
        if elem:
            counts[elem] = counts.get(elem, 0) + n

    return counts


class Mechanism:
    """Incremental mechanism builder with SVD validation."""

    def __init__(self):
        self.reactions = {}      # {idx: reaction_data_dict}
        self.pool = {}           # {idx: reaction_data_dict} (available but not added)
        self.ref_species = {}    # {species: formation_energy} (reference/descriptor species)
        self.site_label = ''     # e.g. '_Cu_111'
        self.A_override = {}     # {idx: pre-exponential} override A from data_source

    @classmethod
    def from_json(cls, path, metal='Cu', facet='111', ref=None):
        """Load reaction pool from data_source.json.

        Args:
            path: path to data_source.json
            metal: metal name (e.g. 'Cu')
            facet: facet (e.g. '111')
            ref: reference key (e.g. 'ref-Grabow2011:...'). If None, use all.
        """
        with open(path) as f:
            data = json.load(f)

        all_rxns = data[metal][facet]
        mech = cls()
        mech.site_label = f'_{metal}_{facet}'

        # Merge all refs or select one
        if ref:
            refs = [ref] if isinstance(ref, str) else ref
        else:
            refs = list(all_rxns.keys())

        for r in refs:
            rxn_data = all_rxns[r]
            for k, v in rxn_data.items():
                idx = int(k)
                mech.pool[idx] = v

        return mech

    def add_reactions(self, indices):
        """Add reactions from the pool by index."""
        for idx in indices:
            if idx not in self.pool:
                raise KeyError(f'Reaction {idx} not in pool')
            self.reactions[idx] = self.pool[idx]
        return self

    def add_reaction(self, idx):
        """Add a single reaction from the pool."""
        return self.add_reactions([idx])

    def set_references(self, ref_dict):
        """Set reference species with formation energies.

        Args:
            ref_dict: {'*': 0, 'CO2_g': 0, 'CO_g': 0, 'H2_g': 0}
        """
        self.ref_species = dict(ref_dict)
        return self

    def set_preexponentials(self, A_dict):
        """Override pre-exponential factors for specific reactions.

        Args:
            A_dict: {reaction_idx: A_value} e.g. {9: 1.195e12, 10: 4.667e11}
        """
        self.A_override.update(A_dict)
        return self

    def _get_species_and_M(self):
        """Build species list and stoichiometric matrix from current reactions."""
        species_set = set()
        sorted_rxns = sorted(self.reactions.keys())

        for idx in sorted_rxns:
            rxn = self.reactions[idx]
            reactants, products = _parse_reaction(rxn['reac'])
            for sp in list(reactants.keys()) + list(products.keys()):
                species_set.add(_clean_species(sp))

        species = sorted(species_set)
        sp_idx = {s: i for i, s in enumerate(species)}
        n_sp = len(species)
        n_rxn = len(sorted_rxns)

        M = np.zeros((n_rxn, n_sp))
        dE = np.zeros(n_rxn)
        Ea = np.zeros(n_rxn)
        omega = np.zeros(n_rxn)

        for i, idx in enumerate(sorted_rxns):
            rxn = self.reactions[idx]
            reactants, products = _parse_reaction(rxn['reac'])
            for sp, coeff in reactants.items():
                M[i, sp_idx[_clean_species(sp)]] = -coeff
            for sp, coeff in products.items():
                M[i, sp_idx[_clean_species(sp)]] = coeff
            dE[i] = rxn['dE']
            Ea[i] = rxn['Ea']
            omega[i] = rxn.get('w', 0.5)

        return species, sp_idx, M, dE, Ea, omega, sorted_rxns

    def validate(self, verbose=True):
        """SVD validation of the mechanism.

        Checks:
        1. Rank of M vs atomic conservation: null(M) must equal n_atom_types
        2. Formation energies are consistent (M @ dEf = dEr)
        """
        species, sp_idx, M, dE, Ea, omega, rxn_ids = self._get_species_and_M()

        U, S, Vt = svd(M, full_matrices=True)
        rank = int(np.sum(S > 1e-10))
        null_dim = len(species) - rank

        # Build atomic composition matrix
        all_atoms = set()
        for sp in species:
            all_atoms.update(_count_atoms(sp).keys())
        atom_list = sorted(all_atoms)
        n_atoms = len(atom_list)

        Ma = np.zeros((len(species), n_atoms))
        for i, sp in enumerate(species):
            counts = _count_atoms(sp)
            for j, atom in enumerate(atom_list):
                Ma[i, j] = counts.get(atom, 0)

        # Check: each reaction must conserve atoms (M @ Ma should be zero)
        atom_balance = M @ Ma  # (n_rxn, n_atoms)
        max_imbalance = np.max(np.abs(atom_balance))

        if verbose:
            gas = [s for s in species if '_g' in s]
            surf = [s for s in species if '_g' not in s]
            print(f'Species: {len(species)} ({len(gas)} gas + {len(surf)} surface)')
            print(f'Reactions: {len(rxn_ids)}')
            print(f'Atom types: {atom_list} ({n_atoms})')
            print(f'Rank(M): {rank}, Null space dim: {null_dim}')

            if null_dim == n_atoms:
                print(f'  OK: null(M) = {null_dim} = n_atoms = {n_atoms} (fully connected)')
            elif null_dim > n_atoms:
                extra = null_dim - n_atoms
                print(f'  WARNING: null(M) = {null_dim} > n_atoms = {n_atoms}')
                print(f'  {extra} disconnected subnetwork(s) — some species are unreachable')
                # Identify disconnected species
                null_vecs = Vt[rank:, :]  # (null_dim, n_species)
                for k in range(n_atoms, null_dim):
                    involved = np.where(np.abs(null_vecs[k]) > 0.1)[0]
                    disc_sp = [species[i] for i in involved]
                    print(f'    Disconnected group {k-n_atoms+1}: {disc_sp}')
            else:
                print(f'  ERROR: null(M) = {null_dim} < n_atoms = {n_atoms} (impossible)')

            if max_imbalance > 1e-10:
                bad_rxns = np.where(np.max(np.abs(atom_balance), axis=1) > 1e-10)[0]
                print(f'  ATOM IMBALANCE in reactions: {[rxn_ids[i] for i in bad_rxns]}')
                for i in bad_rxns:
                    atoms_off = {atom_list[j]: int(atom_balance[i, j])
                                 for j in range(n_atoms) if abs(atom_balance[i, j]) > 1e-10}
                    print(f'    R{rxn_ids[i]}: {atoms_off}')
            else:
                print(f'  Atom balance: OK (all reactions conserve atoms)')

        # Compute formation energies if references are set
        if self.ref_species:
            ref_clean = {_clean_species(k) if self.site_label in k else k: v
                         for k, v in self.ref_species.items()}

            ref_cols = [sp_idx[s] for s in ref_clean if s in sp_idx]
            other_cols = [i for i in range(len(species)) if i not in ref_cols]

            M_red = M[:, other_cols]
            M_ref = M[:, ref_cols]
            dEf_ref = np.array([[ref_clean[species[c]]] for c in ref_cols])

            dEr_prime = dE.reshape(-1, 1) - M_ref @ dEf_ref

            U_r, S_r, Vt_r = svd(M_red, full_matrices=True)
            rank_red = int(np.sum(S_r > 1e-10))
            S_inv = np.zeros_like(S_r)
            S_inv[:rank_red] = 1.0 / S_r[:rank_red]
            dEf = Vt_r.T @ np.diag(S_inv) @ (U_r.T @ dEr_prime)[:len(S_inv)]

            # Reconstruction error
            err = np.abs(M_red @ dEf - dEr_prime)
            max_err = float(np.max(err))
            r2 = float(np.corrcoef(
                (M_red @ dEf).flatten(),
                dEr_prime.flatten()
            )[0, 1] ** 2) if len(dEr_prime) > 1 else 1.0

            if verbose:
                print(f'  Formation energy fit: max|err|={max_err:.2e} eV, R²={r2:.6f}')

            # Store
            self._formation_energies = {}
            for i, col in enumerate(other_cols):
                self._formation_energies[species[col]] = float(dEf[i, 0])
            for sp, e in ref_clean.items():
                self._formation_energies[sp] = e

            return {'rank': rank, 'null_dim': null_dim, 'max_err': max_err, 'r2': r2}

        return {'rank': rank, 'null_dim': null_dim}

    def build(self, T=593.0, gas_constant_kJ=8.31456e-3):
        """Build circx-compatible arrays at temperature T.

        Returns:
            M_stoich: (n_species, 2*n_rxn) stoichiometric matrix (fwd/rev columns)
            logk: (2*n_rxn,) log rate constants
            splabels: list of species labels
            info: dict with metadata
        """
        species, sp_idx, M_rxn, dE, Ea, omega, rxn_ids = self._get_species_and_M()
        n_rxn = len(rxn_ids)
        n_sp = len(species)

        # Reorder: gas first, then surface
        gas = [s for s in species if '_g' in s]
        surf = [s for s in species if '_g' not in s]
        ordered = gas + surf
        reorder = [sp_idx[s] for s in ordered]

        # Stoichiometric matrix: (n_species, 2*n_rxn)
        # Column 2j = forward of reaction j, column 2j+1 = reverse
        M_stoich = np.zeros((n_sp, 2 * n_rxn))
        for j in range(n_rxn):
            M_stoich[:, 2 * j] = M_rxn[j, reorder]       # forward
            M_stoich[:, 2 * j + 1] = -M_rxn[j, reorder]  # reverse

        # Rate constants from Arrhenius: k = A * exp(-Ea / (R*T))
        # Pre-exponential from TST: A = kB*T/h * exp(dS/R)
        # For now use the Grabow convention: A from data, Ea in eV
        eV_to_kJ = 96.485

        va = np.zeros(2 * n_rxn)
        vea = np.zeros(2 * n_rxn)

        for j, idx in enumerate(rxn_ids):
            rxn = self.reactions[idx]
            Ea_f = rxn['Ea']               # eV
            dE_r = rxn['dE']               # eV
            Ea_r = max(Ea_f - dE_r, 0.0)   # thermodynamic consistency

            # Pre-exponential: use override if available, else from data
            if idx in self.A_override:
                A_abs = self.A_override[idx]
            else:
                A = rxn.get('A', 1)
                if A == 1:
                    # A=1 means non-activated (adsorption): use kBT/h
                    kBT_h = 1.380649e-23 * T / 6.62607e-34
                    A_abs = kBT_h
                else:
                    # A already includes partition function ratio (from vibrational freqs)
                    A_abs = float(A)

            va[2 * j] = A_abs
            va[2 * j + 1] = A_abs
            vea[2 * j] = Ea_f * eV_to_kJ       # kJ/mol
            vea[2 * j + 1] = Ea_r * eV_to_kJ   # kJ/mol

        logk = np.log(va) - vea / (gas_constant_kJ * T)

        # Clean labels: gas gets _g, surface gets _s
        labels = []
        for s in ordered:
            clean = _clean_species(s)
            if '_g' in clean:
                labels.append(clean)
            elif '*' in clean:
                labels.append(clean.replace('*', '*_s'))
            else:
                labels.append(clean + '_s')

        return M_stoich, logk, labels, {
            'n_gas': len(gas),
            'n_surf': len(surf),
            'n_rxn': 2 * n_rxn,
            'T': T,
            'rxn_ids': rxn_ids,
            'species': ordered,
        }

    def info(self):
        """Print mechanism summary."""
        species, sp_idx, M, dE, Ea, omega, rxn_ids = self._get_species_and_M()
        gas = [s for s in species if '_g' in s]
        surf = [s for s in species if '_g' not in s]
        print(f'Mechanism: {len(rxn_ids)} reactions, {len(species)} species '
              f'({len(gas)} gas + {len(surf)} surface)')
        print(f'Reactions in model: {rxn_ids}')
        print(f'Available in pool: {sorted(set(self.pool.keys()) - set(self.reactions.keys()))}')

    def pssh_sweep(self, T_target, P_bar, x0_mf, T_start=800.0, n_steps=10,
                   max_iter=5000, atol=1e-7):
        """Solve PSSH by cooling from T_start to T_target.

        Uses each converged solution as initial guess for the next temperature.
        Returns coverages at T_target.

        Args:
            T_target: target temperature (K)
            P_bar: total pressure (bar)
            x0_mf: gas mole fractions array (n_gas,)
            T_start: starting temperature (K), should be high enough for easy convergence
            n_steps: number of temperature steps
        """
        import jax.numpy as jnp
        from circx.mkm.pssh import pssh

        T_schedule = np.linspace(T_start, T_target, n_steps)
        gas_constant_kJ = 8.31456e-3

        # Initial uniform coverage
        z = np.ones(len(self._get_species_and_M()[0]) -
                    len([s for s in self._get_species_and_M()[0] if '_g' in s]))
        z = z / z.sum()

        x0_bar = np.array(x0_mf) * P_bar

        for i, T in enumerate(T_schedule):
            M, logk, labels, info = self.build(T=T, gas_constant_kJ=gas_constant_kJ)
            M_jax = jnp.array(M, dtype=jnp.float64)
            mkm = pssh(M_jax, labels, fnormalized=False)
            mparams = [jnp.array(logk, dtype=jnp.float64)]
            nobs = info['n_gas']

            x0_full = jnp.concatenate((jnp.array(x0_bar), jnp.array(z)))
            sol = mkm.pssh_xl(mparams, [x0_full, jnp.float64(T)],
                              max_iter=max_iter, atol=atol, rtol=1e-3)
            z = np.array(sol['x'][nobs:])
            res = float(jnp.max(jnp.abs(sol['residuals'])))

            if i == 0 or i == len(T_schedule) - 1 or res > 1e-4:
                print(f'  T={T:.0f}K: max|res|={res:.2e}, sum(θ)={z.sum():.6f}')

        return z, mkm, mparams, info

    def can_add(self, idx, verbose=True):
        """Check if adding reaction idx introduces new species or changes rank."""
        if idx not in self.pool:
            print(f'R{idx} not in pool')
            return False

        rxn = self.pool[idx]
        reactants, products = _parse_reaction(rxn['reac'])
        new_species = set()
        current_species = set()
        if self.reactions:
            current_species = set(self._get_species_and_M()[0])

        for sp in list(reactants.keys()) + list(products.keys()):
            clean = _clean_species(sp)
            if clean not in current_species:
                new_species.add(clean)

        if verbose:
            print(f'R{idx}: {rxn["reac"]}')
            print(f'  Ea={rxn["Ea"]:.2f} eV, dE={rxn["dE"]:+.2f} eV')
            if new_species:
                print(f'  New species: {new_species}')
            else:
                print(f'  No new species (all already in mechanism)')

        return True
