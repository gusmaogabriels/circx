(stoichiometry)=
# Stoichiometry and directional reaction rates

Each row of $\mathbf M$ represents a species. Each column represents a directed step with one nonnegative rate. A reverse step has its own column and rate. There is no need for a separate “forward minus reverse” source formula.


```{math}
:label: eq-stoichiometry-1
\mathbf s=\mathbf M\mathbf r,\qquad r_j=k_j(\mathbf p,T)\,\psi_j(\mathbf a),\qquad r_j\geq0
```


For elementary mass action, $\psi_j=\prod_i a_i^{\nu^-_{ij}}$. The reactant matrix $\boldsymbol\nu^-$ and product matrix $\boldsymbol\nu^+$ define $\mathbf M=\boldsymbol\nu^+-\boldsymbol\nu^-$. In circx’s inspected masked-product convention, reactant orders come from $\max(-M_{ij},0)$. For a general mechanism with a species on both sides of a step, keep the separate reactant matrix: net stoichiometry alone cannot recover that rate law.

## Gas-only mechanism

For homogeneous $A\rightleftharpoons B$,

```{math}
:label: eq-gas-only-stoich
\mathbf M=\begin{bmatrix}-1&1\\1&-1\end{bmatrix},\qquad
\mathbf r=\begin{bmatrix}k_1c_A\\k_2c_B\end{bmatrix},\qquad
\mathbf1^T\mathbf M=0.
```

The same source construction applies without surface rows. This mechanism conserves total moles. Other mechanisms conserve elemental inventories without necessarily conserving total gas moles.

## A compact CO-oxidation mechanism

Illustrative mechanism with 3 gas species, 3 surface states and 6 directed steps. This illustrative mechanism is separate from the larger PSU mechanism.

**CO adsorption pair**

```{math}
:label: eq-stoichiometry-2
\mathrm{CO_g}+*\rightleftharpoons\mathrm{CO}*
```

Columns 1 and 2

**O₂ adsorption pair**

```{math}
:label: eq-stoichiometry-3
\mathrm{O_{2,g}}+2*\rightleftharpoons2\mathrm O*
```

Columns 3 and 4

**CO₂ formation pair**

```{math}
:label: eq-stoichiometry-4
\mathrm{CO}*+\mathrm O*\rightleftharpoons\mathrm{CO_{2,g}}+2*
```

Columns 5 and 6

## Invariants constrain changes


```{math}
:label: eq-stoichiometry-5
\boldsymbol\ell^T\mathbf M=0\quad\Longrightarrow\quad\boldsymbol\ell^T\mathbf s=0
```


Carbon, oxygen and total surface sites are conserved by every column of this example. For one unit-occupancy site pool, $\mathbf 1^T\mathbf M_*=0$.

## Conservation does not enforce positivity


```{math}
:label: eq-stoichiometry-6
\mathbf 1^T\mathbf c_*=1,\qquad\mathbf c_*\geq0
```


The first is an affine constraint. The second is an inequality. The point (1.1, −0.1, 0) has the right sum and an invalid coverage. Reactant-dependent rate laws and a suitable numerical method must also preserve feasible states.

## Units and activities

In the surface example, **r** is reaction progress per mole of sites per second. In the homogeneous example it is reaction progress per gas volume per second. Gas activities may be normalized partial pressures, and surface activities may be site fractions. Choosing activities or concentrations changes the units and meaning of the rate constants. Multiplying gas concentrations and coverages into a single numerical vector does not make their physical units equal.

For multi-dentate species or multiple site pools, use a weighted site matrix $\mathbf L_*^T\mathbf M_*=0$ and prescribed capacities $\mathbf L_*^T\mathbf c_*=\mathbf b_*$.

## Matrix for the surface example

Rows are CO(g), O₂(g), CO₂(g), vacant site, CO* and O*. Columns follow the three directional pairs above.

```{math}
:label: eq-coox-stoich-matrix
\mathbf M=\begin{bmatrix}
-1&1&0&0&0&0\\0&0&-1&1&0&0\\0&0&0&0&1&-1\\
-1&1&-2&2&2&-2\\1&-1&0&0&-1&1\\0&0&2&-2&-1&1
\end{bmatrix}.
```

## Separating flow from reaction on a transient window

For a cell with molar inventory vector $\mathbf n$, let
$\Delta\mathbf n_{\mathrm{tr}}$ be the time integral of its signed inward
species flows on **all** faces, including advection and dispersion. Then

$$
\Delta\mathbf n - \Delta\mathbf n_{\mathrm{tr}}
= \mathbf M\,\Delta\boldsymbol\xi .
$$

Use the same time intervals and inventory basis on both sides. An instrument
reading needs an observation model before it can be interpreted as inventory.
For an immobile adsorbate the transport row is zero unless surface migration
is modeled. Interior fluxes cancel when adjacent cell inventories are summed.
For a rate per catalyst mass or per site, convert to the same molar basis
before integrating. A directional extent already integrated from elementary
rates is chemical.

* `circx.extent_balance(M, inventories, transport_increments, extent_increments)`
  returns accumulation, net transport, inferred chemical production and the
  closure residual for **every** interval. The residual compares inferred
  production with production independently calculated from the supplied extents.
  A balance cannot distinguish extents differing by a vector in the kernel of
  $\mathbf M$.
* To look for lumpable rates, evaluate the **full** reactor on representative
  transients and fit interval rates (extent increments divided by elapsed
  time) in their original column order. `circx.fit_rate_lumping` uses pivoted
  orthogonalization and a through-origin least-squares fit. Each row of
  `coefficients` gives one original rate as a combination of the retained
  rate columns. Constant nonzero throughput is preserved. Several named rates
  can depend on two or more retained rates. Discrete pivots can change across
  training windows. A relation among rates may represent common forcing or a
  species balance.
* On an independent trajectory, `circx.replay_rate_lumping` tests the frozen
  coefficients against each rate and accumulated species error. Given a
  physical closure for the retained rates, `circx.make_lumped_source` builds
  the chemical RHS from the corresponding columns of
  $\mathbf M_{\mathrm{eff}}=\mathbf M\mathbf C$, where $\mathbf r\simeq
  \mathbf C\,\mathbf r_{\mathrm{ret}}$ uses zero padding in the original order.
  Each left-null inventory of $\mathbf M$ is therefore preserved by the chemical
  RHS. Add the original transport operator and check the coupled trajectory,
  admissibility, and outputs at the same clocks. If a fit, replay or field
  check fails, retain the full rate laws.

## Testing PSSH and partial equilibrium

`circx.make_partition_screen` takes the same physical inputs and named species
and reaction indices as `circx.chemical_dae`. Here each stoichiometric column is
the **forward** column of a step, and the callback returns two nonnegative arrays
in that order. The factory returns the solver-ready partition and a callable
`assess(t, full_state, parameters, horizon)`. Build each candidate on the host.
Use `jax.jit` on the assessment and `jax.vmap` over nodes or times. A callback
for transport must include the neighboring states or face fluxes needed for
the local balance. During a local directional derivative, neighboring states
are held fixed; check the complete spatially coupled model separately.

* For **PSSH**, select species rows and test the full accumulation
  $\mathbf T+\mathbf M(\mathbf r_{\mathrm f}-\mathbf r_{\mathrm r})$ there.
  Supply an absolute storage-rate allowance per row, a relative tolerance
  against gross chemical throughput plus absolute net transport, and a minimum
  gross chemical throughput. The selected block must also restore perturbations
  on the forcing timescale. A stationary flowing gas can have nonzero chemical
  production.
* For **QE**, select independent reversible columns. Each pair must have both
  directional rates above the exchange floor and satisfy
  $|r_{\mathrm f}-r_{\mathrm r}|/(r_{\mathrm f}+r_{\mathrm r})$ within tolerance.
  Test restoration jointly on the span of the selected stoichiometric columns.
  Opposing imbalances across steps cannot establish partial equilibrium.
  A dependent stoichiometric cycle needs a separate thermodynamic consistency
  check before imposing independent equations.

For both tests, scale the independent state coordinates by `state_scales`.
If $\mathbf J$ is the corresponding local block Jacobian, the reported decay
rate is $-\lambda_{\max}[(\mathbf J+\mathbf J^\mathsf T)/2]$. Its product with
the shortest relevant forcing or slow-state time must exceed `min_decay_times`.
This sufficient instantaneous contraction test depends on the scaling and may
reject a stable nonnormal block. A second test measures the smallest singular
value of the row-normalized constraint Jacobian projected onto the algebraic
coordinate directions. Only the selected QE chemistry enters its fast-field
decay test. The original flow remains active in the solver and in the PSSH test.

Evaluate every resolved window, especially before and after feed or temperature
changes. This screen nominates a fixed partition for validation. Compare the
resulting DAE to the full ODE with independent time refinement before using
it in a fit. For a parameter derivative, freeze the selected indices and test
the reconstructed physical outputs. A reference for the combined open-reactor
example, its state and gradient tolerances, and moving-front rejection controls
is in `tests/test_extent_reduction.py`.

See the [proofs and counterexamples](examples/extent-proofs.md) for exact rate lumps,
all-time QE error bounds and product lost during a PSSH feed switch.
