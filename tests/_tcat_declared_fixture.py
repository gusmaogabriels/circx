"""Public parsed-mechanism fixture; no TCAT/private data are imported.

The DTO exercises the adapter's parsed Mechanism contract. It is not evidence
that an actual TCAT child or its parser/thermochemical slot builder was loaded.
Four nodes use the pinned TCAT upwind2/PSU stencil, including centred node1 and
the omitted outlet convection. Transport coefficients are declared synthetic.
"""
from copy import deepcopy
from types import SimpleNamespace


TIMES = 4
NODES = 4
TOTAL = 1.5
DT = 0.02
CT = 0.2
RHO = 0.08
EPS = 0.4
VELOCITY = 0.07
INERT = 0.82
INJECTOR_FRACTION = 0.8
DISPERSION = (0.03, 0.04)
INLET = ((0.12, 0.025), (0.16, 0.030), (0.09, 0.045), (0.14, 0.020))
INITIAL_GAS = ((0.10, 0.025), (0.09, 0.024), (0.08, 0.023))
OCCUPIED = ((0.12,), (0.10,), (0.09,), (0.08,))
INPUT_NAMES = ("k_native", "K_slot") + tuple(
    f"inlet_{i}_{s}" for i in range(TIMES) for s in ("A", "B")) + tuple(
    f"theta0_{i}" for i in range(NODES)) + tuple(
    f"c0_{i}_{s}" for i in range(1, NODES) for s in ("A", "B"))


def solve(matrix, rhs):
    """Small float Gaussian solve used only to prepare public P/q constants."""
    a = [list(row) + [value] for row, value in zip(matrix, rhs)]
    n = len(a)
    for j in range(n):
        pivot = max(range(j, n), key=lambda i: abs(a[i][j]))
        a[j], a[pivot] = a[pivot], a[j]
        if a[j][j] == 0:
            raise ValueError("Singular public transport matrix")
        scale = a[j][j]
        a[j] = [v / scale for v in a[j]]
        for i in range(n):
            if i != j:
                factor = a[i][j]
                a[i] = [v - factor * w for v, w in zip(a[i], a[j])]
    return [row[-1] for row in a]


def transport_definition():
    # Directly written four-node coefficients; not a call to the candidate or
    # TCAT's matrix builder. u is interstitial, D is the dispersion coefficient.
    dz = 1.0 / 3.0
    half_adv = VELOCITY / EPS / (2 * dz)
    matrices, boundary = [], []
    for dispersion in DISPERSION:
        d = dispersion / dz**2
        matrices.append(((-2*d, d-half_adv, 0.0),
                         (d+4*half_adv, -2*d-3*half_adv, d),
                         (0.0, 2*d, -2*d)))
        boundary.append((d+half_adv, -half_adv, 0.0))
    gradient = ((-1/(2*dz), 0.0, 1/(2*dz), 0.0),
                (1/(2*dz), -4/(2*dz), 3/(2*dz), 0.0),
                (0.0, 0.0, 0.0, 0.0))
    return matrices, boundary, gradient


def operators():
    matrices, boundary, gradient = transport_definition()
    half = DT / 2
    ps, qs = [], []
    for matrix, inlet in zip(matrices, boundary):
        left = [[float(i == j) - half * matrix[i][j] / 2 for j in range(3)] for i in range(3)]
        right = [[float(i == j) + half * matrix[i][j] / 2 for j in range(3)] for i in range(3)]
        columns = [solve(left, [right[i][j] for i in range(3)]) for j in range(3)]
        ps.append([[columns[j][i] for j in range(3)] for i in range(3)])
        qs.append(solve(left, [half * z for z in inlet]))
    return dict(species=("A", "B"), P_half=ps, q_half=qs, gradient=gradient,
                dt=DT, concentration_total=TOTAL, temperature_K=300.0,
                void_fraction=EPS, superficial_velocity=VELOCITY,
                inert_feed_fraction=INERT, injector_fraction=INJECTOR_FRACTION,
                injector_species="A")


def mechanism(*, activity_basis="concentration", closure=False):
    common = dict(denominator=None, forward_unit=False, reverse_unit=False)
    adsorption = dict(common, reversible=True, reactants={}, products={0: 1},
                      gas_reactant="A", gas_product=None, sites_left=1,
                      sites_right=0, rate_sites=1, forward_index=None,
                      reverse_index=None, equilibrium_index=1,
                      constraint={"kind": "thermodynamic_closure", "equilibrated": True}
                      if closure else {"kind": "equilibrated"})
    reaction = dict(common, reversible=False, reactants={0: 1}, products={},
                    gas_reactant=None, gas_product="B", sites_left=0,
                    sites_right=1, rate_sites=0, forward_index=0,
                    reverse_index=None, equilibrium_index=None, constraint=None)
    return SimpleNamespace(gas=("A", "B"), adsorbates=("A*",), n_slots=2,
                           steps=(adsorption, reaction), equilibrated_steps=(0,),
                           quasi_steady=(), activity_basis=activity_basis,
                           gas_constant=8.31446261815324)


def configuration(*, activity_basis="concentration", closure=False):
    bed = SimpleNamespace(site_density_mol_per_kg=CT, bulk_density_kg_per_m3=RHO,
                          void_fraction=EPS, length_m=1.0)
    grid = SimpleNamespace(n_nodes=NODES, convection="upwind2", outlet="psu",
                           spacing=lambda length: length / (NODES - 1))
    return mechanism(activity_basis=activity_basis, closure=closure), bed, grid, operators()


def nominal(case="occupied"):
    if case not in ("clean", "occupied"):
        raise ValueError("Unknown public fixture")
    theta = ((0.0,),) * NODES if case == "clean" else OCCUPIED
    return ((0.7 * CT, 2.0) + tuple(v for row in INLET for v in row)
            + tuple(row[0] for row in theta) + tuple(v for row in INITIAL_GAS for v in row))


def unpack(values):
    if len(values) != 20:
        raise ValueError("Expected all twenty packed numerical input coordinates")
    k = list(values[:2])
    inlet = [list(values[2+2*i:4+2*i]) for i in range(TIMES)]
    theta = [[values[10+i]] for i in range(NODES)]
    gas = [list(values[14+2*i:16+2*i]) for i in range(NODES-1)]
    return k, inlet, theta, gas


def copy_mechanism(mech):
    return deepcopy(mech)
