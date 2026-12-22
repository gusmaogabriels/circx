(subspaces)=
# Stoichiometric subspaces

A singular-value decomposition creates orthonormal coordinate systems for species changes and reaction-rate combinations.

During model construction, `decompose_stoichiometry` uses the same absolute
cutoff `prec` for the gas, surface and projected gas matrices. It retains
positive singular values at or above that cutoff. A full-column-rank matrix
has a right null basis with zero columns.


```{math}
:label: eq-subspaces-1
\mathbf M=\mathbf U^{\mathrm{R}}\boldsymbol\Sigma^{\mathrm{R}}\big(\mathbf V^{\mathrm{R}}\big)^{\mathsf T},\qquad q_M=\operatorname{rank}(\mathbf M)
```


```{math}
:label: eq-subspaces-2
\big(\mathbf U^{\mathrm{R}}\big)^{\mathsf T}\mathbf U^{\mathrm{R}}=\mathbf I,\qquad\big(\mathbf V^{\mathrm{R}}\big)^{\mathsf T}\mathbf V^{\mathrm{R}}=\mathbf I
```


## Species range $\mathbf U^{\mathrm{R}}$


```{math}
:label: eq-subspaces-3
\mathcal R(\mathbf M)
```


Possible chemical source directions in species space.

$n\times q_M$

## Species invariants $\mathbf U^{\mathrm{N}}$


```{math}
:label: eq-subspaces-4
\mathcal N(\mathbf M^T)
```


Linear combinations unchanged by chemistry.

$n\times(n-q_M)$

## Active rate coordinates $\mathbf V^{\mathrm{R}}$


```{math}
:label: eq-subspaces-5
\mathcal R(\mathbf M^T)
```


Rate combinations that contribute to species sources.

$n_r\times q_M$

## Rate null space $\mathbf V^{\mathrm{N}}$


```{math}
:label: eq-subspaces-6
\mathcal N(\mathbf M)
```


Rate changes invisible in the instantaneous source.

$n_r\times(n_r-q_M)$

## Species coordinates and rate coordinates are different.


```{math}
:label: eq-subspaces-7
\mathbf s=\mathbf U^{\mathrm{R}}\boldsymbol\eta,\qquad\boldsymbol\eta=\boldsymbol\Sigma^{\mathrm{R}}\big(\mathbf V^{\mathrm{R}}\big)^{\mathsf T}\mathbf r
```


```{math}
:label: eq-subspaces-8
\mathbf r=\mathbf V^{\mathrm{R}}\boldsymbol\alpha+\mathbf V^{\mathrm{N}}\boldsymbol\beta
```


Changing **β** leaves **M r** unchanged. It can still alter individual reaction turnover, nonnegativity, thermodynamic feasibility or the kinetic parameter interpretation.


```{math}
:label: eq-subspaces-9
\mathbf P^{\mathrm{R}}=\mathbf U^{\mathrm{R}}\big(\mathbf U^{\mathrm{R}}\big)^{\mathsf T},\qquad\mathbf P^{\mathrm{N}}=\mathbf U^{\mathrm{N}}\big(\mathbf U^{\mathrm{N}}\big)^{\mathsf T}
```


A projection into the species range enforces stoichiometric compatibility of a source. It does not enforce nonnegative concentrations or a valid directional-rate witness.

$\mathbf V^{\mathrm{R}}\boldsymbol\alpha\geq0$ is a constraint on reconstructed directional rates. Positive coordinates **α** alone do not ensure it, because singular vectors contain both signs.

**If you decompose Mᵀ instead:** $\mathbf M^T=\mathbf V^{\mathrm{R}}\boldsymbol\Sigma^{\mathrm{R}}\big(\mathbf U^{\mathrm{R}}\big)^{\mathsf T}$. Its left singular vectors live in reaction space. This is the basis relevant to reaction-path and rate-coordinate formulations. The side and dimensions matter more than the letter used to name the basis.

## Phase-block SVD explains the PSSH construction.


```{math}
:label: eq-subspaces-10
\mathbf M_*=\mathbf U_*^{\mathrm{R}}\boldsymbol\Sigma_*^{\mathrm{R}}\big(\mathbf V_*^{\mathrm{R}}\big)^{\mathsf T}
```


```{math}
:label: eq-subspaces-11
\mathbf M_*\mathbf r=0\quad\Longleftrightarrow\quad\big(\mathbf V_*^{\mathrm{R}}\big)^{\mathsf T}\mathbf r=0\quad\Longleftrightarrow\quad\mathbf r=\mathbf V_*^{\mathrm{N}}\mathbf a
```


```{math}
:label: eq-subspaces-12
\mathbf s_{\mathrm g}=\underbrace{\mathbf M_{\mathrm g}\mathbf V_*^{\mathrm{N}}}_{\mathbf M_{\rm PSSH}}\mathbf a
```


The surface can have zero net accumulation while gas conversion continues. The right null space of the *surface block* contains the null space of the full mechanism and is strictly larger when surface-balanced rates can still convert gas. A rate in the full null space changes neither phase.

**Example full matrix**

6 × 6, rank 3.  
3 source directions and 3 rate-null directions.

**Example surface block**

3 × 6, rank 2.  
1 site invariant and 4 surface-balanced rate directions.

**Net gas conversion under PSSH**

One independent conversion direction for this illustrative CO-oxidation mechanism.

## How circx names these bases

`Ur, Un, Vr, Vn` refer to the full matrix. In the inspected phase decomposition, `Uro, Uno, Vro, Vno` are gas-block bases, and `Url, Unl, Vrl, Vnl` are surface-block bases. The code constructs `Mpssh = M_g @ Vnl` and a surface constraint from a row-scaled `Vrl.T`.

The historical coupling operator is assembled from structural projectors:


```{math}
:label: eq-subspaces-13
\mathbf C_{\rm struct}=\mathbf P_{\mathrm g}^{\mathrm{R}}-\big(\mathbf P_*^{\mathrm{N}}-\mathbf P_{\mathrm g}^{\mathrm{N}}\big)
```


With complete orthogonal complements, $\mathbf P_{\mathrm g}^{\mathrm{R}}+\mathbf P_{\mathrm g}^{\mathrm{N}}=\mathbf I$, so this equals $\mathbf I-\mathbf P_*^{\mathrm{N}}=\mathbf P_*^{\mathrm{R}}$. Its ideal eigenvalues are 0 and 1. It selects structural constraints, not kinetic time scales.

## Stoichiometric SVD is not kinetic mode analysis

### Change the rate constants, keep M

The stoichiometric bases stay the same. They describe allowed changes and invariants of the mechanism.

### Recompute the chemical Jacobian


```{math}
:label: eq-subspaces-14
\mathbf J_{\rm chem}=\mathbf B\mathbf M\frac{\partial\mathbf r}{\partial\mathbf x}
```


Here $\mathbf B$ converts the stoichiometric source into state-derivative units and is assumed constant in the displayed Jacobian. Its modes depend on the state and rates. Computational singular perturbation (CSP) uses kinetic Jacobians and associated bases, with additional care for non-normality and changing modes. An SVD of M alone does not remove stiffness.

## When no surface exists

Use the full homogeneous stoichiometric matrix for range, null-space and conservation analysis. There is no surface-block SVD, site-capacity constraint or PSSH equation to construct. Do not add a dummy surface just to make a specialized wrapper accept the model.

For a closed system, compatible inventory coordinates can be written as $\mathbf n=\mathbf n_0+\mathbf U^{\mathrm{R}}\mathbf q$. Open-system flow can change the left-null inventories, so those coordinates need the appropriate externally driven contribution.
