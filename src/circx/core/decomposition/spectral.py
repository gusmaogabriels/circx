"""Experimental first derivatives of a changing spectral reduction.

This is an operator building block, not an exhaustion policy or an integrator.
The selected cluster consists of decaying eigenvalues with abs(lambda)*h > c.
Its membership is locally constant. Its projector and restricted inverse still
depend on J, and that dependence must be retained in transient sensitivities.

For diagonalizable J = V diag(lambda) V^-1, the Frechet derivative of a matrix
function is V [L_f * (V^-1 dJ V)] V^-1, with divided differences L_f. Apply this
to the cluster indicator and to its restricted reciprocal. This differentiates
the operators, without differentiating arbitrarily normalized eigenvectors.
It is a standard matrix-function derivative, not a new CSP algorithm.

Contract: real finite square matrices with a reasonably conditioned eigenbasis;
first derivatives away from selection boundaries. Complex conjugate pairs stay
together; repeated eigenvalues within one cluster need no pairwise division.
Unsupported decompositions return NaN operators. Boundary derivatives return
NaN. Callers must inspect ``split_diagnostics`` and handle rejection/fallback.
Higher derivatives are not supplied (JAX's general eig derivative is unavailable).
Conservation/algebraic constraints must first be placed in valid coordinates.
"""
import jax
import jax.numpy as jnp


def _spectrum(J, h, c):
    if J.ndim != 2 or J.shape[0] != J.shape[1] or J.shape[0] == 0:
        raise ValueError("J must be a nonempty square matrix")
    if not jnp.issubdtype(J.dtype, jnp.floating):
        raise TypeError("J must have a real floating dtype")
    if jnp.ndim(h) != 0 or jnp.ndim(c) != 0:
        raise ValueError("h and c must be scalars")
    lam, V = jnp.linalg.eig(J)
    Vi = jnp.linalg.solve(V, jnp.eye(J.shape[0], dtype=V.dtype))
    mag = jnp.abs(lam)
    selected = (lam.real < 0) & (mag*h > c)
    inv = selected / jnp.where(selected, lam, 1.)
    Q = (V * selected[None, :]) @ Vi
    F = (V * inv[None, :]) @ Vi
    cond = jnp.linalg.cond(V)
    eps = jnp.finfo(J.dtype).eps
    imag = jnp.maximum(jnp.max(jnp.abs(Q.imag)),
                       jnp.max(jnp.abs(F.imag))/jnp.maximum(1., jnp.max(jnp.abs(F))))
    usable = (jnp.all(jnp.isfinite(J)) & jnp.all(jnp.isfinite(Q))
              & jnp.all(jnp.isfinite(F)) & (cond < 1e8)
              & (imag <= 1000*eps*jnp.maximum(1., cond))
              & jnp.isfinite(h) & (h > 0) & jnp.isfinite(c) & (c > 0))
    # Both membership tests can produce a switch. A zero conservation eigenvalue
    # below the timescale threshold is not a decaying/growing selection boundary.
    threshold_margin = jnp.min(jnp.abs(mag*h-c))/jnp.maximum(c, eps)
    stability_margin = jnp.min(jnp.where(mag*h >= c,
        jnp.abs(lam.real)/jnp.maximum(mag, eps), jnp.inf))
    margin = jnp.minimum(threshold_margin, stability_margin)
    differentiable = usable & (margin > 1000*eps)
    return lam, V, Vi, selected, Q, F, usable, differentiable, cond, margin, imag


def split_diagnostics(J, h, c=1.):
    """Non-differentiated diagnostics for the exact split used by the operators.

    ``usable`` concerns the forward decomposition; ``differentiable`` also
    excludes numerical proximity to a membership boundary. These are local
    checks, not estimates of trajectory/reduction or sensitivity error.
    """
    J, h, c = jax.tree_util.tree_map(jax.lax.stop_gradient, (J, h, c))
    *_, w, Q, F, usable, differentiable, cond, margin, imag = _spectrum(J, h, c)
    return dict(n_fast=jnp.sum(w), usable=usable, differentiable=differentiable,
                condition=cond, selection_margin=margin, imaginary_leak=imag)


@jax.custom_jvp
def decaying_mode_operators(J, h, c=1.):
    """Return retained projector P and fast restricted inverse F.

    P = I - V diag(w) V^-1; F = V diag(w/lambda) V^-1.
    Forward and reverse first derivatives include the changing subspace. The
    h/c derivatives are zero within a fixed membership region, not at a switch.
    This eigenvalue rule alone does not certify that a fast mode is exhausted.
    """
    *_, Q, F, usable, _, _, _, _ = _spectrum(J, h, c)
    return (jnp.where(usable, jnp.eye(J.shape[0], dtype=J.dtype)-Q.real, jnp.nan),
            jnp.where(usable, F.real, jnp.nan))


@decaying_mode_operators.defjvp
def _operators_jvp(primals, tangents):
    J, h, c = primals
    dJ, dh, dc = tangents
    lam, V, Vi, w, Q, F, usable, differentiable, *_ = _spectrum(J, h, c)
    primal = (jnp.where(usable, jnp.eye(J.shape[0], dtype=J.dtype)-Q.real, jnp.nan),
              jnp.where(usable, F.real, jnp.nan))
    cross = w[:, None] != w[None, :]
    gap = jnp.where(cross, lam[:, None]-lam[None, :], 1.)
    inv = w / jnp.where(w, lam, 1.)
    mask = w.astype(J.dtype)
    LQ = jnp.where(cross, (mask[:, None]-mask[None, :])/gap, 0.)
    # Within the fast cluster, the reciprocal divided difference is exactly
    # -1/(lambda_i lambda_j), also at a repeated eigenvalue and on the diagonal.
    LF = jnp.where(cross, (inv[:, None]-inv[None, :])/gap,
                   -inv[:, None]*inv[None, :])
    LQ = jnp.where(differentiable, LQ, jnp.nan)
    LF = jnp.where(differentiable, LF, jnp.nan)
    E = Vi @ dJ @ V
    dP = -(V @ (LQ*E) @ Vi).real
    dF = (V @ (LF*E) @ Vi).real
    # Keep the tangent rule linear, including explicitly undefined h/c
    # derivatives at a switch, so JAX can transpose it for reverse mode.
    boundary = jnp.where(differentiable, 0., jnp.nan)*(dh+dc)
    return primal, (dP+boundary, dF+boundary)
