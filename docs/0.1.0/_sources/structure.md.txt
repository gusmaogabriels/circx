# Structure, reduction and derivatives

Structure should be declared from the actual problem. Stoichiometry supplies
useful structure in chemistry. Other models can supply conservation rows,
constraint Jacobians, mass matrices or sparse block operators.

## Linear invariants and independent coordinates

Suppose a fixed matrix $\mathbf L$ defines exact constraints
$\mathbf L\mathbf y=\mathbf b$. If $\mathbf y_{\rm ref}$ satisfies them and
$\mathbf N$ is an orthonormal basis for $\mathcal N(\mathbf L)$, then

```{math}
:label: eq-general-compatible-coordinates
\mathbf y=\mathbf y_{\rm ref}+\mathbf N\mathbf q,\qquad
\mathbf L\mathbf N=\mathbf0.
```

An SVD of $\mathbf L$ can construct $\mathbf N$. The compatible coordinates
preserve the declared linear constraints. They do not establish positivity or
enforce other nonlinear conditions. Open-system forcing can change conserved
quantities. If the reference or basis changes with time or parameters, include
that dependence in the dynamics and derivatives.

For a chemical inventory source $\mathbf M\mathbf r$, conservation rows obey
$\mathbf L\mathbf M=0$. This is the connection to the
[stoichiometric subspaces](subspaces.md) used by the chemistry adapter. A
general non-chemical problem does not need an artificial reaction matrix.

## Block coupling and elimination

At an implicit step or nonlinear root, let the correction equations be

```{math}
:label: eq-general-block-system
\begin{bmatrix}\mathbf K_{xx}&\mathbf K_{xz}\\
\mathbf K_{zx}&\mathbf K_{zz}\end{bmatrix}
\begin{bmatrix}\delta\mathbf x\\\delta\mathbf z\end{bmatrix}
=-\begin{bmatrix}\mathbf R_x\\\mathbf R_z\end{bmatrix}.
```

When the eliminated block is invertible, solve the reduced system with
$\mathbf K_{xx}-\mathbf K_{xz}\mathbf K_{zz}^{-1}\mathbf K_{zx}$ and reconstruct
the other correction. Implement inverses as linear solves. Exact block
elimination preserves the coupled equations. Replacing a dynamic equation by
an equilibrium condition changes the model and needs separate justification.

## Implicit sensitivity

On a regular selected branch of $\mathbf g(\mathbf x,\mathbf z,\mathbf p)=0$,

```{math}
:label: eq-general-implicit-tangent
\frac{\partial\mathbf z}{\partial\mathbf x}
=-\mathbf g_{\mathbf z}^{-1}\mathbf g_{\mathbf x},\qquad
\frac{\partial\mathbf z}{\partial\mathbf p}
=-\mathbf g_{\mathbf z}^{-1}\mathbf g_{\mathbf p}.
```

The reduced dynamics include this response. The reverse state map is not
generally an inverse Jacobian. A branch switch, singular root or changing active
set can invalidate a smooth derivative rule. Forward and reverse derivatives,
and each requested second-derivative route, need their own controls.

## Scaling and kinetic modes

Consistent row and column scaling can improve a linear solve's conditioning.
An orthogonal rotation alone does not change the 2-norm condition number of a
nonsingular square matrix. Removing exact redundant coordinates can remove a
singularity, but does not guarantee that the reduced dynamics are nonstiff.

Mode-based reduction uses the live dynamic Jacobian and its timescales. A
stoichiometric or conservation SVD alone cannot identify fast kinetic modes.
The existing experimental CSP components are not a general accuracy or
gradient guarantee for every system.
