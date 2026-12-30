(numerics)=
# Chemical reduction and preconditioning

Orthonormal bases remove redundancy. Scaling balances magnitudes. Implicit differentiation carries a solved constraint into sensitivities.

## Choose coordinates for the declared model

For a closed homogeneous mechanism at constant volume, write $\mathbf c=\mathbf c_0+\mathbf U^{\mathrm{R}}\mathbf q$ using the full stoichiometric range. For mixed phases, perform conservation analysis in compatible inventory units or include the storage conversion. Inlet and outlet exchange can drive conserved inventories, so an open reactor needs those contributions as well.

The following reduced constraint specializes to a surface PSSH model. A gas-only dynamic model omits that surface constraint entirely.

## Remove exact null directions


```{math}
:label: eq-numerics-1
\mathbf c_*=\mathbf c_{*,0}+\mathbf U_*^{\mathrm{R}}\mathbf q
```


Keep the site invariants fixed and solve only independent equations. Positivity remains a constraint on the reconstructed state.

## Choose independent balances


```{math}
:label: eq-numerics-2
\mathbf g=\mathbf D_r\big(\mathbf V_*^{\mathrm{R}}\big)^{\mathsf T}\mathbf r
```


Nonzero diagonal row scaling **Dr** preserves the root set. circx’s inspected constraint builder scales each row by its largest absolute coefficient.

## Balance units and magnitudes


```{math}
:label: eq-numerics-3
\mathbf D_F^{-1}\mathbf J\mathbf D_x\,\delta\mathbf y=-\mathbf D_F^{-1}\mathbf F
```


Recover $\delta\mathbf x=\mathbf D_x\delta\mathbf y$. Scale both the Jacobian and residual consistently. Measure the conditioning and accuracy of the transformed solve.


```{math}
:label: eq-numerics-4
\underbrace{\big(\boldsymbol\Sigma_*^{\mathrm{R}}\big)^{-1}\big(\mathbf U_*^{\mathrm{R}}\big)^{\mathsf T}}_{\text{SVD transform}}\qquad\underbrace{\mathbf M_*\mathbf r}_{\text{surface balance}}=\big(\mathbf V_*^{\mathrm{R}}\big)^{\mathsf T}\mathbf r
```


This connects the SVD directly to the reduced constraint. Project onto the independent species directions, then divide by the retained stoichiometric singular values. It removes redundancy and the singular-value scaling of **M***. The Jacobian of the rate law remains, so this is not a complete kinetic preconditioner.

**An orthogonal rotation alone does not improve the 2-norm condition number of a nonsingular square system.** Removing exact redundant directions can make the reduced problem well posed. Further equilibration or preconditioning can help, but the retained kinetic system may still be stiff or ill-conditioned. Small singular values need a physically justified rank tolerance.

## Numerical workflow

1. **Build the mechanism.** Check species order, directional columns, rate conventions, site occupancies and units.
2. **Construct bases and constraints.** Keep structural matrices static where possible and preserve capacities in the chosen coordinates.
3. **Evaluate the local kinetics.** Evaluate activities and thermochemical parameters for the participating phases.
4. **Assemble dynamic and algebraic blocks.** Integrate the declared dynamic states. If a surface PSSH model is present, select an admissible root and include its sensitivities. A gas-only model has no surface block.
5. **Integrate the reactor.** Use suitable error control, boundary treatment and conservation checks. Validate whole trajectories.
6. **Differentiate and fit.** Check first and second derivatives against known-answer or independent controls before interpreting uncertainty.

## Why the implicit derivative must survive the implementation

At a regular root $\mathbf g(\mathbf q,\mathbf p)=0$, the derivative is $\mathbf q_{\mathbf p}=-\mathbf g_{\mathbf q}^{-1}\mathbf g_{\mathbf p}$. Higher derivatives must include the dependence of both Jacobians on the state and parameters.

## From reaction paths to kinetic parameters


```{math}
:label: eq-numerics-5
\mathbf h_\phi=\mathbf V^{\mathrm{R}}\boldsymbol\alpha_\phi+\mathbf V^{\mathrm{N}}\boldsymbol\beta_\phi,\qquad\mathbf M\mathbf h_\phi=\mathbf U^{\mathrm{R}}\boldsymbol\Sigma^{\mathrm{R}}\boldsymbol\alpha_\phi
```


A path-first method can infer compatible chemical sources alongside transport and the measured gas traces, then fit a shared kinetic model to the reconstructed concentrations and rates. Full reaction-null components do not change the instantaneous source. A later kinetic fit still needs feasible directional rates and a common rate law across conditions.

For an open reactor, subtract transport before imposing chemical range compatibility. The total concentration derivative need not lie in the stoichiometric range because flow can change conserved inventories.

## Structural ambiguity


```{math}
:label: eq-numerics-6
\mathbf M\mathbf V^{\mathrm{N}}=0
```


Different reaction-rate vectors can produce the same source. This is a property of the mechanism.

## Experimental identifiability


```{math}
:label: eq-numerics-7
\mathbf J_y=\frac{\partial\widehat{\mathbf y}}{\partial\mathbf p},\qquad\mathbf I=\mathbf J_y^T\boldsymbol\Sigma_\epsilon^{-1}\mathbf J_y
```


Different parameter combinations can produce indistinguishable observations. This depends on rates, experiment design, observation operators and noise. SVD of **M** and SVD of **Jy** answer different questions.

The observed likelihood Hessian also includes residual-weighted second derivatives. A prior adds curvature without adding experimental information. Path uncertainty must propagate into the subsequent parameter fit.
