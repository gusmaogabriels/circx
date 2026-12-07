import jax.numpy as jnp


def coupling_operator(Vro, Vnl, Vno):
    A = Vro.dot(Vro.T) - (Vnl.dot(Vnl.T) - Vno.dot(Vno.T))
    return A


def csp_pointers(A, threshold=1e-12):
    e, p = jnp.linalg.eigh(A)
    Vi = p[:, jnp.abs(e) > threshold]
    return Vi, e, p


def constraint_matrices(Vrl, Vi):
    A = Vrl.T
    A = A / jnp.abs(A).max(axis=1).reshape(-1, 1)
    B = jnp.hstack((Vi,)).T
    B = B / jnp.abs(B).max(axis=1).reshape(-1, 1)
    return A, B


def secondary_decompositions(U_matrices, prec=1e-12):
    result = {}
    for name, U in U_matrices.items():
        u, s, vt = jnp.linalg.svd(U.T)
        Ur = u[:, :len(s)][:, s >= prec]
        Un = jnp.hstack((u[:, :len(s)][:, s < prec], u[:, len(s):]))
        e, p = jnp.linalg.eigh(U @ U.T)
        Ur_ = p[:, :len(e)][:, e >= prec]
        Un_ = jnp.hstack((p[:, :len(e)][:, e < prec], p[:, len(e):]))
        result[name] = {"Ur": Ur, "Un": Un, "Ur_": Ur_, "Un_": Un_}
    return result
