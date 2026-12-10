(coupling)=
# Gas–surface coupling

This chapter specializes the general balance to gas–surface chemistry. Both state vectors determine the local surface reaction rates. Gas-only chemistry omits the surface state and surface balance entirely. A mixed mechanism additionally contributes its homogeneous source to the gas balance.

```{raw} html
<figure class="coupling-figure" aria-labelledby="coupling-heading">
<div class="figure-heading" id="coupling-heading">Local kinetic coupling at spatial node <i>i</i></div>
<fieldset class="coupling-controls">
<legend>Trace a balance</legend>
<label><input type="radio" name="coupling-trace" value="both" checked> Both</label>
<label><input type="radio" name="coupling-trace" value="gas"> Gas</label>
<label><input type="radio" name="coupling-trace" value="surface"> Surface</label>
</fieldset>

<label class="coupling-diagram-option"><input type="checkbox" name="coupling-diagram"> Show full diagram</label>
<div class="coupling-wide" role="region" aria-label="Kinetic coupling diagram" tabindex="0">
<svg aria-labelledby="couplingTitle" aria-describedby="couplingDesc" class="coupling-drawing" role="img" viewbox="0 0 1100 470">
<title id="couplingTitle">Two state vectors determine one rate vector, which enters both phase balances</title>
<desc id="couplingDesc">Gas concentrations and surface coverages at node i both feed the local rate vector r. The gas stoichiometric rows map r into the gas balance, which also contains transport from other nodes. The surface rows map the same r into the surface balance. Integrating both balances updates the two states. Temperature and parameters also enter the rate law. Dashed lines represent state evolution, not a second chemical reaction.</desc>
<defs><marker id="dep-arrow" markerheight="6" markerwidth="6" orient="auto-start-reverse" refx="9" refy="5" viewbox="0 0 10 10"><path d="M0 0 L10 5 L0 10 Z" fill="context-stroke"></path></marker></defs>
<g class="dependency-lines" fill="none" marker-end="url(#dep-arrow)" stroke-width="1.6">
<path class="gas-line" d="M239 145 C315 145 320 221 392 221"></path>
<path class="surface-line" d="M239 329 C315 329 320 253 392 253"></path>
<path data-balance="gas" class="gas-line" d="M665 229 C727 229 735 145 799 145"></path>
<path data-balance="surface" class="surface-line" d="M665 245 C727 245 735 329 799 329"></path>
<path class="parameter-line" d="M532 120 V185"></path>
<path data-balance="gas" class="gas-line feedback-line" d="M934 94 V35 H129 V101"></path>
<path data-balance="surface" class="surface-line feedback-line" d="M934 379 V426 H129 V374"></path>
</g>
<text data-balance="gas" class="feedback-label gas-text" text-anchor="middle" x="530" y="24">Integrate the gas balance → updated gas concentrations</text>
<text data-balance="surface" class="feedback-label surface-text" text-anchor="middle" x="530" y="452">Integrate the surface balance → updated coverages</text>
<foreignobject height="100" width="190" x="47" y="105"><div class="figure-state gas-text" xmlns="http://www.w3.org/1999/xhtml"><span>Gas concentrations</span><div class="math notranslate nohighlight">\[\mathbf c_{{\mathrm g},i}(t)\]</div></div></foreignobject>
<foreignobject height="100" width="190" x="47" y="285"><div class="figure-state surface-text" xmlns="http://www.w3.org/1999/xhtml"><span>Surface coverages</span><div class="math notranslate nohighlight">\[\mathbf c_{*,i}(t)\]</div></div></foreignobject>
<foreignobject height="63" width="255" x="405" y="64"><div class="figure-parameters" xmlns="http://www.w3.org/1999/xhtml"><span>Temperature &amp; kinetic parameters</span><div class="math notranslate nohighlight">\[T_i,\ \mathbf p\]</div></div></foreignobject>
<rect class="rate-outline" height="107" width="273" x="392" y="185"></rect>
<foreignobject height="86" width="253" x="402" y="201"><div class="figure-rate" xmlns="http://www.w3.org/1999/xhtml"><span>The same directional rate vector</span><div class="math notranslate nohighlight">\[\mathbf r_i=\mathbf r(\mathbf c_{{\mathrm g},i},\mathbf c_{*,i},\mathbf p,T_i)\]</div></div></foreignobject>
<foreignobject data-balance="gas" height="47" width="83" x="700" y="135"><div class="figure-operator gas-text" xmlns="http://www.w3.org/1999/xhtml"><div class="math notranslate nohighlight">\[\kappa\mathbf M_{\mathrm g}\]</div></div></foreignobject>
<foreignobject data-balance="surface" height="47" width="83" x="700" y="303"><div class="figure-operator surface-text" xmlns="http://www.w3.org/1999/xhtml"><div class="math notranslate nohighlight">\[\mathbf M_*\]</div></div></foreignobject>
<foreignobject data-balance="gas" height="122" width="283" x="805" y="94"><div class="figure-balance gas-text" xmlns="http://www.w3.org/1999/xhtml"><span>Gas balance</span><div class="math notranslate nohighlight">\[\dot{\mathbf c}_{{\mathrm g},i}=\mathcal T_i+\kappa\mathbf M_{\mathrm g}\mathbf r_i\]</div><small>Neighboring gas states enter through <i>𝒯ᵢ</i>.</small></div></foreignobject>
<foreignobject data-balance="surface" height="122" width="283" x="805" y="280"><div class="figure-balance surface-text" xmlns="http://www.w3.org/1999/xhtml"><span>Surface balance</span><div class="math notranslate nohighlight">\[\dot{\mathbf c}_{*,i}=\mathbf M_*\mathbf r_i\]</div><small>No surface transport in this model.</small></div></foreignobject>
</svg>
</div>
<div class="coupling-compact tex2jax_process">
<dl>
<dt>Inputs at node <i>i</i></dt>
<dd>Gas concentrations \(\mathbf c_{\mathrm g,i}\), surface coverages \(\mathbf c_{*,i}\), kinetic parameters \(\mathbf p\) and temperature \(T_i\).</dd>
<dt>Shared directional rates</dt>
<dd>\(\mathbf r_i=\mathbf r(\mathbf c_{\mathrm g,i},\mathbf c_{*,i},\mathbf p,T_i)\)</dd>
<dt data-balance="gas">Gas balance</dt>
<dd data-balance="gas">\(\dot{\mathbf c}_{\mathrm g,i}=\mathcal T_i+\kappa\mathbf M_{\mathrm g}\mathbf r_i\)<br>Transport couples neighboring gas states. Integration updates the gas concentrations.</dd>
<dt data-balance="surface">Surface balance</dt>
<dd data-balance="surface">\(\dot{\mathbf c}_{*,i}=\mathbf M_*\mathbf r_i\)<br>Integration updates the local coverages. Surface transport is absent in this model.</dd>
</dl>
</div>
<figcaption>Both state vectors enter the same rate law. The two row blocks of <span class="math notranslate nohighlight">\(\mathbf M\)</span> send that rate vector to the two phase balances. <span class="coupling-key">Solid arrows show mathematical dependence. Dashed arrows show how integrating the balances changes the states used by the next rate evaluation.</span></figcaption>
</figure>
```

## Local dependence

A gas perturbation can change every reaction involving that gas. A coverage perturbation can change reaction rates and available sites. Either perturbation can therefore change *both* phase balances.

## Spatial dependence

$\mathcal T_i$ couples gas states across the grid through advection, dispersion and the velocity closure. The surface at another node responds through the gas that reaches it. There is no direct surface-to-surface transport term here.

## Dynamic surface: retain both state blocks.

```{math}
:label: eq-coupling-1
\begin{bmatrix}\dot{\mathbf c}_{\mathrm g}\\\dot{\mathbf c}_*\end{bmatrix}=\begin{bmatrix}\mathcal T_{\mathrm g}+\kappa\mathbf M_{\mathrm g}\mathbf r\\\mathbf M_*\mathbf r\end{bmatrix}
```

```{math}
:label: eq-coupling-2
\mathbf J=\begin{bmatrix}\mathbf J_{\mathcal T}+\kappa\mathbf M_{\mathrm g}\mathbf r_{\mathbf c_{\mathrm g}}&\kappa\mathbf M_{\mathrm g}\mathbf r_{\mathbf c_*}\\\mathbf M_*\mathbf r_{\mathbf c_{\mathrm g}}&\mathbf M_*\mathbf r_{\mathbf c_*}\end{bmatrix}
```

The displayed block form treats transport coefficients as prescribed. If velocity or dispersion depends on chemistry, differentiate that dependence too. On a spatial grid, each cell contributes a local chemical block and transport adds neighboring-cell coupling.

## PSSH: solve an algebraic surface constraint.

The pseudo-steady-state hypothesis (PSSH) replaces fast surface dynamics by a local algebraic balance. It does not require the gas to be steady.


```{raw} html
<figure class="pssh-schematic" id="pssh-coupling" aria-labelledby="pssh-title">
  <figcaption class="figure-heading" id="pssh-title">How a gas state determines the surface root and the gas derivative</figcaption>
  <ol class="pssh-flow">
    <li>
      <strong>Gas state at node <i>i</i></strong>
      <span class="math notranslate nohighlight">\(\mathbf c_{\mathrm g,i}\)</span>
      <span>Supply the current gas concentrations, temperature and kinetic parameters.</span>
    </li>
    <li>
      <strong>Surface root</strong>
      <span class="math notranslate nohighlight">\(\mathbf A_*\mathbf r_i=\mathbf 0\)</span>
      <span>Solve for the independent coverages on the selected branch. Evaluate the directional rates at that root.</span>
    </li>
    <li>
      <strong>Gas derivative</strong>
      <span class="math notranslate nohighlight">\(\mathcal T_i+\kappa\mathbf M_{\mathrm g}\mathbf r_i\)</span>
      <span>Add the local chemical source to transport from neighboring gas states.</span>
    </li>
  </ol>
  <p class="pssh-return">Integrate the gas balance. At each new gas evaluation, solve the surface constraint again.</p>
</figure>
```

```{math}
:label: eq-coupling-3
\mathbf c_*=\mathbf c_{*,0}+\mathbf U_*^{\mathrm{R}}\mathbf q
```

```{math}
:label: eq-coupling-4
\mathbf g(\mathbf c_{\mathrm g},\mathbf q,\mathbf p)=\mathbf A_*\mathbf r=\mathbf0
```

The independent coordinates **q** preserve surface invariants. $\mathbf A_*$ spans the row space of $\mathbf M_*$. It removes redundant surface equations.

```{math}
:label: eq-coupling-5
\dot{\mathbf c}_{\mathrm g}=\mathbf f(\mathbf c_{\mathrm g},\mathbf q,\mathbf p)
```

The gas balance uses the surface root. During a transient simulation, PSSH is a model reduction whose adequacy must be checked against surface dynamics. A small nonlinear residual alone is not a trajectory-error bound.

```{math}
:label: eq-coupling-6
\frac{\partial\mathbf q}{\partial\mathbf c_{\mathrm g}}=-\mathbf g_{\mathbf q}^{-1}\mathbf g_{\mathbf c_{\mathrm g}},\qquad\frac{\partial\mathbf q}{\partial\mathbf p}=-\mathbf g_{\mathbf q}^{-1}\mathbf g_{\mathbf p}
```

```{math}
:label: eq-coupling-7
\frac{d\mathbf f}{d\mathbf c_{\mathrm g}}=\mathbf f_{\mathbf c_{\mathrm g}}-\mathbf f_{\mathbf q}\mathbf g_{\mathbf q}^{-1}\mathbf g_{\mathbf c_{\mathrm g}}
```

This is the implicit function theorem on a regular selected root branch. In code, solve a linear system rather than explicitly forming an inverse. The final displayed equation is the reduced gas Jacobian, including the surface response.

**About “dxg/dxl” and “dxl/dxg”.** The gas-to-surface tangent follows from the chosen constraint and coordinate chart. A reverse map needs its own regular chart. These Jacobians are often rectangular and are not generally inverses. A tangent predictor also needs nonlinear correction, branch selection and feasibility checks.

## What should a step controller check?

Check temporal or axial local error, surface-root residual, physical gas and coverage states, site capacities, conserved inventories or fluxes, and reconstruction error. Compare full trajectories to a converged reference. Being tangent to an algebraic constraint is useful, but does not itself certify an invariant kinetic slow manifold or an accurate trajectory.
