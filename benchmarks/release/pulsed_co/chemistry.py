"""Dimensionless axial bed, three mobile gases and four single-site adsorbates."""
import math
import numpy as np


def feed_values(t, xp=None):
    # The compact CO pulse starts and ends at nodes of all four time grids.
    start, stop = 0.75, 2.25
    phase = (t - start) / (stop - start)
    if xp is None:
        co = 0.55 * math.sin(math.pi * phase)**2 if 0 < phase < 1 else 0.0
    else:
        co = xp.where((phase > 0) & (phase < 1), 0.55 * xp.sin(xp.pi * phase)**2, 0.0)
    return co, 0.18, 0.0


def initial_state(case):
    # Measured and fixed across trial parameters. Oxygen-only equilibrium at truth.
    k = case['rates']
    precursor_ratio = k[2] * 0.18 / k[3]
    oxygen_ratio = math.sqrt(k[4] * precursor_ratio / k[5])
    vacancy = 1.0 / (1.0 + precursor_ratio + oxygen_ratio)
    row = [0., 0.18, 0., 0., precursor_ratio * vacancy, oxygen_ratio * vacancy, 0.]
    return np.tile(row, (case['cells'], 1))


def node_rhs(left, center, right, inlet, k, case, first, last):
    """Primitive scalar operations also accept vectors, JAX tracers and discopt expressions."""
    co, oxygen, product, a, b, d, e = center
    site = 1 - a - b - d - e
    uptake_co = k[0]*co*site - k[1]*a
    uptake_o2 = k[2]*oxygen*site - k[3]*b
    split = k[4]*b*site - k[5]*d*d
    burn = k[6]*a*d - k[7]*e*site
    release = k[8]*e - k[9]*product*site
    dz = case['length']/case['cells']
    speed = case['superficial_velocity']/case['porosity']
    diffusivity = case['dispersion']
    capacity = case['site_capacity']/case['porosity']
    result = []
    for s, source in enumerate((-uptake_co, -uptake_o2, release)):
        flux_left = speed*inlet[s] if first else speed*left[s] - diffusivity*(center[s]-left[s])/dz
        flux_right = speed*center[s] if last else speed*center[s] - diffusivity*(right[s]-center[s])/dz
        result.append((flux_left-flux_right)/dz + capacity*source)
    return (*result, uptake_co-burn, uptake_o2-split, 2*split-burn, burn-release)
