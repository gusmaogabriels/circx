import jax.numpy as jnp


def _subspaces(M, threshold):
    u, s, vt = jnp.linalg.svd(M, full_matrices=True)
    rank = int(jnp.count_nonzero((s >= threshold) & (s > 0)))
    v = vt.conj().T
    return u[:, :rank], u[:, rank:], v[:, :rank], v[:, rank:], s[:rank]


def get_svd(M, threshold=1e-12):
    """Retain positive singular values at or above the absolute threshold."""
    Ur, Un, Vr, Vn, singular = _subspaces(M, threshold)
    return {
        'Ur': Ur, 'Un': Un, 'Vr': Vr, 'Vn': Vn,
        'S': jnp.diag(singular), 'Sinv': jnp.diag(jnp.reciprocal(singular)),
    }


def decompose_stoichiometry(M, nobs, prec=1e-12):
    """Use the same absolute cutoff for surface, gas and projected gas blocks."""
    Url, Unl, Vrl, Vnl, _ = _subspaces(M[nobs:, :], prec)
    Uro, Uno, Vro, Vno, _ = _subspaces(M[:nobs, :], prec)

    # PSSH projection
    Mpssh = M[:nobs, :] @ Vnl
    svd_pssh = get_svd(Mpssh, threshold=prec)

    return {
        'Vrl': Vrl,
        'Vnl': Vnl,
        'Url': Url,
        'Unl': Unl,
        'Vro': Vro,
        'Vno': Vno,
        'Uro': Uro,
        'Uno': Uno,
        'Mpssh': Mpssh,
        'svd_pssh': svd_pssh,
    }


def projection_matrices(Ur, Un):
    Pr = Ur @ Ur.T
    Pn = Un @ Un.T
    return Pr, Pn
