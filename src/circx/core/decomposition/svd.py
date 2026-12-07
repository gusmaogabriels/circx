import jax.numpy as jnp


def get_svd(M, threshold=1e-12):
    u, s, vt = jnp.linalg.svd(M)
    s = jnp.concatenate((s, jnp.zeros(u.shape[1] - len(s))))
    sv = jnp.concatenate((s, jnp.zeros(jnp.max(jnp.array([0, vt.T.shape[1] - len(s)])))))
    Un = u[:, s < threshold]
    Ur = u[:, s >= threshold]
    S = jnp.diag((s[:Ur.shape[1]]))
    Sinv = jnp.diag(jnp.reciprocal(s[s >= threshold]))
    if vt.T.shape[1] > len(s):
        Vr = vt.T[:, sv >= threshold]
        Vn = vt.T[:, sv < threshold]
    else:
        Vr = vt.T
        Vn = jnp.empty([1, 1])
    return {'Ur': Ur, 'Un': Un, 'S': S, 'Sinv': Sinv, 'Vr': Vr, 'Vn': Vn}


def decompose_stoichiometry(M, nobs, prec=1e-12):
    # Surface sub-block SVD: M[nobs:, :]
    u, s, vt = jnp.linalg.svd(M[nobs:, :])
    Vrl = vt.T[:, :jnp.sum(s > prec)]
    Vnl = vt.T[:, jnp.sum(s > prec):]
    Url = u[:, :jnp.sum(s > prec)]
    Unl = u[:, jnp.sum(s > prec):]

    # Gas sub-block SVD: M[:nobs, :]
    u, s, vt = jnp.linalg.svd(M[:nobs, :])
    Vro = vt.T[:, :jnp.sum(s > prec)]
    Vno = vt.T[:, jnp.sum(s > prec):]
    Uro = u[:, :jnp.sum(s > prec)]
    Uno = u[:, jnp.sum(s > prec):]

    # PSSH projection
    Mpssh = M[:nobs, :] @ Vnl
    svd_pssh = get_svd(Mpssh)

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
