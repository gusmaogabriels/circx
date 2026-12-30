(transport)=
# Dispersion, advection, expansion, catalysis.

The equations below show the surface-catalytic specialization of {eq}`eq-general-axial-pde`. A gas-only PDE omits the surface source and uses $\mathbf M_{\rm h}\mathbf r_{\rm h}$ in concentration/time units. For mixed chemistry, include both sources. The advection and expansion terms come from the same conservative flux derivative.


```{math}
:label: eq-transport-1
\varepsilon_b\partial_t c_{{\mathrm g},s}=\partial_z(\varepsilon_bD_s\partial_z c_{{\mathrm g},s})-\partial_z(u c_{{\mathrm g},s})+\rho_s(\mathbf M_{\mathrm g}\mathbf r)_s
```


For constant porosity and constant axial dispersion coefficients:


```{math}
:label: eq-transport-2
\partial_t c_{{\mathrm g},s}=\underbrace{D_s\partial_{zz}c_{{\mathrm g},s}}_{\text{dispersion}}\underbrace{-\frac{u}{\varepsilon_b}\partial_zc_{{\mathrm g},s}}_{\text{advection}}\underbrace{-\frac{c_{{\mathrm g},s}}{\varepsilon_b}\partial_z u}_{\text{expansion}}\underbrace{+\kappa(\mathbf M_{\mathrm g}\mathbf r)_s}_{\text{catalysis}}
```


## Velocity variation and gas expansion


```{math}
:label: eq-transport-3
-\frac1{\varepsilon_b}\partial_z(u\mathbf c_{\mathrm g})=-\frac{u}{\varepsilon_b}\partial_z\mathbf c_{\mathrm g}-\frac{\mathbf c_{\mathrm g}}{\varepsilon_b}\partial_z u
```


A spatially varying superficial velocity dilutes or concentrates each gas species. Expansion is part of the conservative convective flux, not a second catalytic source.

For constant $T$ and $P$, common $D$ and constant total gas concentration $c_{\rm tot}=P/(R_{\rm gas}T)$, the total-molar balance gives $\partial_z u=(\rho_s/c_{\rm tot})\mathbf 1^T\mathbf M_{\mathrm g}\mathbf r$. Species-dependent dispersion, variable temperature or pressure require their corresponding total-balance terms.

## The unit conversion


```{math}
:label: eq-transport-4
\kappa=\frac{\rho_s}{\varepsilon_b}
```


$\rho_s$: mol sites per bulk bed volume.

$\varepsilon_b$: gas void volume / bulk volume.

$u$: superficial velocity. The gas-phase advective speed is $u/\varepsilon_b$.

$\mathbf r$: mol reaction / mol sites / time. Thus $\kappa\mathbf M_{\mathrm g}\mathbf r$ has concentration-per-time units.

## Initial and boundary conditions are part of the model.


```{math}
:label: eq-transport-5
u(0,t)\mathbf c_{\mathrm g}(0,t)-\varepsilon_b\mathbf D\partial_z\mathbf c_{\mathrm g}(0,t)=u(0,t)\mathbf c_{\mathrm g}^{\rm in}(t)
```


```{math}
:label: eq-transport-6
\partial_z\mathbf c_{\mathrm g}(L,t)=\mathbf0
```


A common axial-dispersion closure: match incoming molar flux at the inlet and use zero dispersive gradient at the outlet.


```{math}
:label: eq-transport-7
\mathbf c_{\mathrm g}(0,t)=\mathbf c_{\mathrm g}^{\rm in}(t),\qquad\partial_z\mathbf c_{\mathrm g}(L,t)=\mathbf0
```


A prescribed concentration inlet is a different boundary model. It is not interchangeable with a flux inlet at finite dispersion. The prescribed-inlet-row formulation is one specific closure.

Supply $\mathbf c_{\mathrm g}(z,0)$ and $\mathbf c_*(z,0)$, plus the entire inlet/conditioning history. PSSH initialization additionally requires a consistent surface root. In a convection-only model, the inlet condition replaces the two-boundary dispersion closure.

## Method of lines: the same blocks at N positions.


```{math}
:label: eq-transport-8
\dot{\mathbf C}_{\mathrm g}=\mathbf D_{zz}\mathbf C_{\mathrm g}\mathbf D-\mathbf A_u\mathbf D_z\mathbf C_{\mathrm g}-\mathbf A_{\rm exp}\mathbf C_{\mathrm g}+\kappa\mathbf R\mathbf M_{\mathrm g}^{T}+\mathbf b_{\rm BC}(t)
```


```{math}
:label: eq-transport-9
\dot{\mathbf C}_*=\mathbf R\mathbf M_*^T
```


**Rows = evolving cells**

```{math}
:label: eq-transport-10
\mathbf C_{\mathrm g}\in\mathbb R^{N\times n_g},\quad\mathbf C_*\in\mathbb R^{N\times n_*}
```


**Rates are local**

```{math}
:label: eq-transport-11
R_{ij}=r_j(\mathbf c_{{\mathrm g},i},\mathbf c_{*,i},\mathbf p,T_i)
```


**Transport matrices**

```{math}
:label: eq-transport-12
\mathbf D_z,\mathbf D_{zz}\in\mathbb R^{N\times N}
```


Here boundary values have been eliminated into $\mathbf b_{\rm BC}$. An implementation that retains an inlet or ghost row instead uses rectangular derivative matrices. $\mathbf A_u=\operatorname{diag}(u_i/\varepsilon_b)$ and $\mathbf A_{\rm exp}=\operatorname{diag}((\partial_z u)_i/\varepsilon_b)$. Variable coefficients are best discretized in conservative flux form.

**Space and time are separate numerical choices.** MOL discretizes space first, then integrates the resulting system in time. Spatial finite differences, finite volumes or collocation are different from collocation in time. Grid size, spatial order, boundary closure and time tolerances all affect the result.
