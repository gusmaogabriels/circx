"""Auto-diff PSSH solver — no analytical Jacobian required.

Same algorithm as pssh_fast.py but computes A @ dr/dx and B @ dr/dx
via forward-mode AD (JVPs) instead of a closed-form formula.

Works with ANY rate law — power-law, LHHW, or user-defined.
The user only provides r(x) via the mkm model; the Jacobian is
computed automatically by JAX.

Two strategies:
  1. Dense JVP (default): n_species JVPs via vmap. Simple, no setup.
  2. Sparse coloring: k JVPs where k = chromatic number of the
     stoichiometric sparsity pattern. Typically k=2-4 for elementary
     reactions (each involves ≤3 species).

Performance vs pssh_fast (analytical):
  Dense JVP:    ~n_species/1 = 20x slower per Newton step (ethylene)
  Sparse color: ~k/1 ≈ 3x slower per Newton step
  After JIT+XLA fusion: gap narrows due to vmap vectorization.
"""

from jax import numpy as jnp, jit, jvp, vmap
from jax.lax import scan, fori_loop, Precision
from functools import partial
import numpy as _np

from circx.mkm.pssh import (_site_reduce_cols, _site_close_incr,
                            _site_normalize)


def _compute_coloring(M):
    """Greedy distance-1 column coloring of the Jacobian sparsity pattern.

    The sparsity pattern of dr/dx is determined by the stoichiometric matrix:
    dr_j/dx_i != 0 iff species i is a reactant of reaction j (M[i,j] < 0).

    Two columns i1, i2 can share a color if they have NO common nonzero row,
    i.e., no reaction has both species as reactants.

    Returns:
        colors: (n_species,) int array, colors[i] = color index for species i
        n_colors: int, number of colors used
        seeds: (n_colors, n_species) seed vectors for compressed JVPs
    """
    M_np = _np.array(M)
    n_species, n_rxn = M_np.shape
    # Sparsity: column i has nonzeros in rows where M[i,:] < 0
    has_nz = (M_np < 0)  # (n_species, n_rxn) bool

    # Conflict graph: species i and j conflict if they share a reaction
    # (both are reactants of at least one common reaction)
    conflict = has_nz @ has_nz.T  # (n_species, n_species)
    _np.fill_diagonal(conflict, 0)

    # Greedy coloring
    colors = _np.full(n_species, -1, dtype=int)
    for i in range(n_species):
        neighbor_colors = set()
        for j in range(n_species):
            if conflict[i, j] and colors[j] >= 0:
                neighbor_colors.add(colors[j])
        c = 0
        while c in neighbor_colors:
            c += 1
        colors[i] = c

    n_colors = int(colors.max()) + 1

    # Build seed vectors: seed[c] = sum of e_i for all i with color c
    seeds = _np.zeros((n_colors, n_species))
    for i in range(n_species):
        seeds[colors[i], i] = 1.0

    return colors, n_colors, seeds


def _auto_AJ_BJ_dense(mkm, mparams_shifted, x_full, theta):
    """Compute A @ dr/dx and B @ dr/dx via dense JVPs (n_species calls).

    No sparsity exploitation. Works for any n_species but costs
    n_species forward evaluations of r(x).
    """
    A = mkm.A
    B = mkm.B

    def r_fn(x):
        return mkm.r(mparams_shifted, [x, theta])

    r = r_fn(x_full)

    # vmap over basis vectors: each JVP gives one column of dr/dx
    # We project immediately: A @ J[:,i] and B @ J[:,i]
    def col_fn(ei):
        _, Ji = jvp(r_fn, (x_full,), (ei,))
        return A.dot(Ji, precision=Precision.HIGHEST), B.dot(Ji, precision=Precision.HIGHEST)

    basis = jnp.eye(x_full.shape[0], dtype=x_full.dtype)
    AJ_cols, BJ_cols = vmap(col_fn)(basis)  # each: (n_species, n_A)
    # AJ_cols[i] = A @ J[:,i], shape (n_A,)
    # Stack: (n_species, n_A) -> transpose to (n_A, n_species)
    return AJ_cols.T, BJ_cols.T, r


def _auto_AJ_BJ_sparse(mkm, mparams_shifted, x_full, theta, seeds, colors, n_colors, sparsity_mask):
    """Compute A @ dr/dx and B @ dr/dx via sparse coloring (k JVPs).

    Strategy: compute compressed J columns via k JVPs, decompress J using
    the known sparsity pattern, then multiply by A and B.

    The coloring groups structurally orthogonal columns of J (the rate Jacobian).
    For each color group, one JVP gives the sum of the grouped columns.
    Since grouped columns have no common nonzero rows, we can extract
    individual column entries using the sparsity mask.

    Args:
        seeds: (n_colors, n_species) seed vectors
        colors: (n_species,) color assignment
        n_colors: number of colors
        sparsity_mask: (n_rxn, n_species) bool — nonzero pattern of dr/dx
    """
    A = mkm.A
    B = mkm.B
    n_rxn = A.shape[1]
    n_sp = x_full.shape[0]

    def r_fn(x):
        return mkm.r(mparams_shifted, [x, theta])

    r = r_fn(x_full)

    # Compressed JVPs: each gives J @ seed_c = sum of J columns in color c
    def compressed_jvp(seed):
        _, Jr = jvp(r_fn, (x_full,), (seed,))
        return Jr  # (n_rxn,) = J @ seed_c

    seeds_jnp = jnp.array(seeds, dtype=x_full.dtype)
    compressed = vmap(compressed_jvp)(seeds_jnp)  # (n_colors, n_rxn)

    # Decompress: for each species i, J[j, i] = compressed[colors[i], j]
    # if sparsity_mask[j, i] is True, else 0.
    # colors: (n_species,) -> compressed[colors] gives (n_species, n_rxn)
    colors_jnp = jnp.array(colors, dtype=jnp.int32)
    J_decompressed = compressed[colors_jnp]  # (n_species, n_rxn)
    # Zero out entries that should be zero according to sparsity
    mask_jnp = jnp.array(sparsity_mask.T, dtype=x_full.dtype)  # (n_species, n_rxn)
    J_decompressed = J_decompressed * mask_jnp  # (n_species, n_rxn)
    # J_decompressed[i, j] = dr_j/dx_i

    # Now multiply: A @ J.T gives (n_A, n_species), B @ J.T gives (n_B, n_species)
    AJ = A.dot(J_decompressed.T, precision=Precision.HIGHEST)  # (n_A, n_species)
    BJ = B.dot(J_decompressed.T, precision=Precision.HIGHEST)  # (n_B, n_species)

    return AJ, BJ, r


def pssh_xl_auto(mkm, mparams, batch, n_iter=7, h=1., rcond=1e-36, use_coloring=True):
    """Auto-diff PSSH solver — drop-in replacement for pssh_xl_fast.

    Same Newton iteration with lstsq + scan, but the Jacobian
    is computed via forward-mode AD instead of analytically.

    Args:
        mkm: pssh model instance (must have .r(), .A, .B, etc.)
        mparams: model parameters
        batch: [x_state, theta]
        n_iter: Newton iterations
        h: step size
        rcond: lstsq regularization
        use_coloring: if True, use graph coloring (faster). If False, dense JVPs.
    """
    xn = batch[0]
    theta = batch[-1]
    x = xn[:][mkm.pgl]
    xg = x[:mkm.nobs]
    xl0 = mkm.sxli(x[mkm.nobs:], mkm.Url.shape[1])

    A = mkm.A
    B = mkm.B

    # Precompute coloring if requested
    if use_coloring:
        colors, n_colors, seeds = _compute_coloring(mkm.M)
        # Sparsity mask: dr_j/dx_i != 0 iff species i is reactant of rxn j
        M_np = _np.array(mkm.M)
        sparsity_mask = (M_np < 0).T  # (n_rxn, n_species)
    else:
        colors, n_colors, seeds, sparsity_mask = None, None, None, None

    def newton_step(xl, _):
        _xl0 = xl
        mparams_shifted = [mparams[0] - jnp.max(mparams[0])] + mparams[1:]
        x_full = jnp.concatenate((xg, mkm.sxl(_xl0)))

        # Auto-diff Jacobian
        if use_coloring:
            full_jacA, full_jacB, r = _auto_AJ_BJ_sparse(
                mkm, mparams_shifted, x_full, theta, seeds, colors, n_colors, sparsity_mask)
        else:
            full_jacA, full_jacB, r = _auto_AJ_BJ_dense(
                mkm, mparams_shifted, x_full, theta)

        # PSSH residuals
        resA = A.dot(r, precision=Precision.HIGHEST)
        resB = B.dot(r, precision=Precision.HIGHEST)

        # Extract surface columns and reduce for simplex
        dpsshA = full_jacA[:, mkm.nobs:]
        dpsshB = full_jacB[:, mkm.nobs:]
        dpsshA = _site_reduce_cols(mkm, dpsshA)
        dpsshB = _site_reduce_cols(mkm, dpsshB)

        # Newton update via lstsq
        sc = jnp.max(dpsshA + dpsshB) / 2. + 1.
        _dxlA = jnp.linalg.lstsq(dpsshA / sc, -resA / sc, rcond=rcond)[0]
        _dxlB = jnp.linalg.lstsq(dpsshB / sc, -resB / sc, rcond=rcond)[0]
        _dxl = (_dxlA + _dxlB) / 2.

        # Simplex constraint
        _dxl = _site_close_incr(mkm, _dxl)

        # Clamp and renormalize
        _xl = _xl0 + h * _dxl
        # Per-site normalisation.  This site was MISSED in the first pass of the
        # MECH-150 fix -- the expression spans a line continuation, so the grep
        # that found the other closures did not match it.  Lane Q3 caught it by
        # measurement: on the 2-pool ORR mechanism pssh_xl_auto returned pool
        # sums 0.5000006 / 0.4999994 (total 1) where pssh_xl_fast returned 1 / 1
        # (total 2) -- the exact 1/P signature this fix exists to remove.
        _xlc = _xl * (_xl > 0) * (_xl <= 1) + 1 * (_xl > 1)
        _xl = _site_normalize(mkm, _xlc)
        return _xl, _xl

    # Initial step + scan
    xl1, _ = newton_step(xl0, None)
    xl_final, _ = scan(newton_step, xl1, jnp.arange(n_iter))

    x_full = jnp.concatenate((xg, mkm.sxl(xl_final)))
    return {
        'x': x_full[mkm.pgli],
        'rates': jnp.dot(mkm.M, mkm.r(mparams, [x_full, theta]), precision=Precision.HIGHEST),
        'residuals': mkm.pssh_res(mparams, xg, xl_final, theta),
        'xl_': xl_final,
    }
