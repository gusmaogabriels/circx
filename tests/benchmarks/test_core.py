"""Core CSP decomposition V&V: SVD of the stoichiometric matrix and the simplex
coordinate maps.

Both claims here have a HAND-COMPUTABLE / EXACT oracle, never a snapshot:

  * SVD stoichiometry (circx.core.decomposition.svd.get_svd):
      For a small surface mechanism whose structure is worked out by hand, the
      numerical rank must equal the count of independent reactions, and the LEFT
      null space (columns of `Un`) must span the conservation laws. Two of those
      laws are the C and O element balances -- produced INDEPENDENTLY by
      vandv.atom_matrix -- and the third is the metal-site balance. The defining
      identity of a conservation law c is c^T M = 0, i.e. atoms/sites are
      conserved in every elementary step; equivalently c lies in the left null
      space and is orthogonal to the range `Ur`. This is cross-checked, not
      snapshotted.

  * Simplex maps (circx.core.decomposition.simplex.normtrig / inormtrig):
      `normtrig` is the trig (Fisher/spherical) parameterization of the
      probability simplex,
          theta_k = (prod_{i<k} sin^2 x_i) cos^2 x_k   (k < n),
          theta_n =  prod_{i<n} sin^2 x_i,
      which sums to 1 by the Pythagorean identity. We verify sum(theta)=1, that
      the map matches this closed form exactly, and that normtrig and inormtrig
      are exact inverses to machine precision in BOTH directions.

Mechanism used for the SVD gate (6 species x 3 reactions):
    R1:  CO_g + *          <->  CO*
    R2:  O2_g + 2*         <->  2 O*
    R3:  CO* + O*          <->  CO2_g + 2*
"""
import numpy as np
import pytest

from tests.benchmarks import vandv


# ---------------------------------------------------------------------------
# Hand-built mechanism (net stoichiometry, one column per reaction)
# ---------------------------------------------------------------------------
# species order: CO_g, O2_g, CO2_g, *, CO*, O*
_SPECIES = ["CO_g", "O2_g", "CO2_g", "*_s", "CO*_s", "O*_s"]
_M = np.array([
    # R1   R2   R3
    [-1.,  0.,  0.],   # CO_g
    [ 0., -1.,  0.],   # O2_g
    [ 0.,  0.,  1.],   # CO2_g
    [-1., -2.,  2.],   # *   (metal site)
    [ 1.,  0., -1.],   # CO*
    [ 0.,  2., -1.],   # O*
], dtype=np.float64)

# The three independent conservation laws c (rows) with c^T M = 0, by hand:
#   C element balance, O element balance, and the metal-site balance.
_SITE_VECTOR = np.array([0., 0., 0., 1., 1., 1.])   # * + CO* + O* = const


@pytest.fixture(scope="module")
def svd():
    import jax.numpy as jnp
    from circx.core.decomposition.svd import get_svd
    return get_svd(jnp.asarray(_M))


# ---------------------------------------------------------------------------
# SVD stoichiometry: rank
# ---------------------------------------------------------------------------
@pytest.mark.verification
def test_rank_matches_independent_count(svd):
    """rank(M) = 3 (three independent reactions), so Ur has 3 columns and Un
    has n_species - 3 = 3. Cross-checked against numpy.linalg.matrix_rank as an
    independent oracle (SVD-based, but a different implementation path)."""
    r_oracle = int(np.linalg.matrix_rank(_M, tol=1e-12))
    assert r_oracle == 3, f"independent rank oracle gives {r_oracle}, expected 3"

    Ur = np.asarray(svd["Ur"])
    Un = np.asarray(svd["Un"])
    assert Ur.shape == (6, 3), f"range basis Ur has shape {Ur.shape}, expected (6,3)"
    assert Un.shape == (6, 3), f"null basis Un has shape {Un.shape}, expected (6,3)"
    # range + null space dimensions partition the species space
    assert Ur.shape[1] + Un.shape[1] == _M.shape[0]


@pytest.mark.verification
def test_singular_vectors_are_orthonormal(svd):
    """Ur and Un together must form an orthonormal basis of R^6."""
    U = np.hstack([np.asarray(svd["Ur"]), np.asarray(svd["Un"])])
    vandv.assert_close(U.T @ U, np.eye(6), atol=1e-12,
                       what="[Ur|Un] orthonormality")


@pytest.mark.verification
def test_svd_reconstructs_stoichiometry(svd):
    """M = Ur @ S @ Vr^T exactly (thin SVD on the reactive subspace)."""
    Ur = np.asarray(svd["Ur"]); S = np.asarray(svd["S"]); Vr = np.asarray(svd["Vr"])
    recon = Ur @ S @ Vr.T
    vandv.assert_close(recon, _M, atol=1e-12, what="SVD reconstruction of M")


# ---------------------------------------------------------------------------
# SVD stoichiometry: left null space == conservation laws / atom balances
# ---------------------------------------------------------------------------
@pytest.mark.conservation
def test_atom_balances_annihilate_stoichiometry():
    """Element balances are conservation laws: A @ M = 0, where A is built
    INDEPENDENTLY from the species formulas by vandv.atom_matrix. This is the
    definition of atom conservation in every elementary step."""
    A, els = vandv.atom_matrix(_SPECIES)
    assert set(els) == {"C", "O"}, f"unexpected elements {els}"
    vandv.assert_close(A @ _M, np.zeros_like(A @ _M), atol=1e-12,
                       what="atom-matrix A @ M (element balance per reaction)")
    # site balance is also annihilating
    vandv.assert_close(_SITE_VECTOR @ _M, np.zeros(3), atol=1e-12,
                       what="site vector @ M")


@pytest.mark.conservation
def test_left_nullspace_spans_conservation_laws(svd):
    """Each conservation law (C balance, O balance, metal-site balance) must lie
    in the left null space span(Un): the null projector Pn = Un Un^T leaves it
    unchanged, and it is orthogonal to the range Ur (Ur^T c = 0)."""
    from circx.core.decomposition.svd import projection_matrices
    A, els = vandv.atom_matrix(_SPECIES)
    Ur = np.asarray(svd["Ur"]); Un = np.asarray(svd["Un"])
    _, Pn = projection_matrices(svd["Ur"], svd["Un"])
    Pn = np.asarray(Pn)

    laws = list(A) + [_SITE_VECTOR]
    names = list(els) + ["site"]
    for name, c in zip(names, laws):
        c = np.asarray(c, float)
        vandv.assert_close(Pn @ c, c, atol=1e-12,
                           what=f"null projector fixes conservation law '{name}'")
        vandv.assert_close(Ur.T @ c, np.zeros(Ur.shape[1]), atol=1e-12,
                           what=f"'{name}' orthogonal to range Ur")


@pytest.mark.conservation
def test_nullspace_dimension_matches_conservation_count(svd):
    """dim(left null space) = n_species - rank = 3, exactly the number of
    independent conservation laws (2 element balances + 1 site balance). Verify
    those three laws are themselves linearly independent (rank 3)."""
    Un = np.asarray(svd["Un"])
    assert Un.shape[1] == 3

    A, _ = vandv.atom_matrix(_SPECIES)
    laws = np.vstack([A, _SITE_VECTOR])
    assert int(np.linalg.matrix_rank(laws, tol=1e-12)) == 3, \
        "the 3 hand-derived conservation laws are not independent"
    # ...and they span the SAME space as Un: projecting Un onto span(laws)
    # recovers Un (both are 3-dim subspaces of R^6, and laws subset null space).
    Q, _ = np.linalg.qr(laws.T)            # orthonormal basis of span(laws)
    P_laws = Q @ Q.T
    vandv.assert_close(P_laws @ Un, Un, atol=1e-12,
                       what="left null space == span(conservation laws)")


# ---------------------------------------------------------------------------
# Simplex coordinate maps
# ---------------------------------------------------------------------------
def _normtrig(angles):
    import jax.numpy as jnp
    from circx.core.decomposition.simplex import normtrig
    return np.asarray(normtrig(jnp.asarray(angles, dtype=jnp.float64), 0.0, 0.0))


def _inormtrig(theta):
    import jax.numpy as jnp
    from circx.core.decomposition.simplex import inormtrig
    return np.asarray(inormtrig(jnp.asarray(theta, dtype=jnp.float64), 0.0, 0.0))


def _trig_reference(angles):
    """Independent closed form of the trig simplex map."""
    a = np.asarray(angles, float)
    sin2, cos2 = np.sin(a) ** 2, np.cos(a) ** 2
    n = len(a)
    theta = np.empty(n + 1)
    cum = 1.0
    for k in range(n):
        theta[k] = cum * cos2[k]
        cum *= sin2[k]
    theta[n] = cum
    return theta


_ANGLE_CASES = [
    np.array([0.4]),
    np.array([0.3, 1.1]),
    np.array([0.9, 0.2, 1.3]),
    np.array([0.6, 1.0, 0.15, 1.2, 0.8]),
]


@pytest.mark.conservation
@pytest.mark.parametrize("angles", _ANGLE_CASES)
def test_normtrig_sums_to_one(angles):
    """normtrig always lands on the probability simplex: sum(theta) = 1."""
    theta = _normtrig(angles)
    assert theta.shape == (len(angles) + 1,)
    assert np.all(theta >= -1e-15), f"negative coverage entry: {theta.min():.3e}"
    vandv.assert_sums_to_one(theta, atol=1e-12, what="normtrig simplex")


@pytest.mark.verification
@pytest.mark.parametrize("angles", _ANGLE_CASES)
def test_normtrig_matches_closed_form(angles):
    """normtrig reproduces the trig parameterization closed form exactly."""
    vandv.assert_close(_normtrig(angles), _trig_reference(angles), atol=1e-14,
                       what="normtrig vs closed-form trig simplex map")


@pytest.mark.verification
@pytest.mark.parametrize("angles", _ANGLE_CASES)
def test_inverse_recovers_angles(angles):
    """inormtrig(normtrig(x)) = x  (reduced -> full -> reduced is identity)."""
    back = _inormtrig(_normtrig(angles))
    vandv.assert_close(back, angles, atol=1e-11,
                       what="inormtrig o normtrig = identity (angles)")


@pytest.mark.verification
def test_forward_recovers_simplex_point():
    """normtrig(inormtrig(theta)) = theta for arbitrary interior simplex points
    (full -> reduced -> full is identity). Points drawn from a Dirichlet so they
    are valid, strictly interior probability vectors -- an independent generator,
    not a snapshot."""
    rng = np.random.default_rng(20260701)
    for n in (2, 3, 4, 6):
        for _ in range(5):
            theta = rng.dirichlet(np.ones(n))
            round_trip = _normtrig(_inormtrig(theta))
            vandv.assert_sums_to_one(round_trip, atol=1e-12, what="round-trip sum")
            vandv.assert_close(round_trip, theta, atol=1e-11,
                               what=f"normtrig o inormtrig = identity (n={n})")
