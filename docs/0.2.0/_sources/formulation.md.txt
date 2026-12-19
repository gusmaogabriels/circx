(formulation)=
# General reaction–reactor formulation

The chemical mechanism, phases, flow and spatial transport are separate modeling choices. A surface phase is optional. Neither a gas-only mechanism nor a well-mixed reactor needs an artificial surface state or PSSH constraint.

## Inventory balance before concentration coordinates

For species inventories in compatible mole units, write

```{math}
:label: eq-inventory-balance
\frac{d\mathbf n}{dt}=\mathbf F_{\rm in}-\mathbf F_{\rm out}
+\sum_a\mathbf M^{(a)}\mathbf R^{(a)}.
```

Here $\mathbf R^{(a)}$ contains directional reaction extents per time in mol/s. Each group may represent homogeneous gas reactions, liquid reactions or surface reactions. Its stoichiometric rows map into the full species inventory. The rate law can depend on any participating phase.

For a constant gas volume, $\mathbf n_{\rm g}=V_{\rm g}\mathbf c_{\rm g}$. For a fixed site inventory, $\mathbf n_*=N_s\mathbf c_*$. These storage factors turn the inventory equations into concentration or coverage equations. A changing volume or site capacity requires its product-rule contribution.

## Homogeneous and surface rates have different bases

Let $\mathbf r_{\rm h}$ be homogeneous reaction rates per gas volume and $\mathbf r_{\rm s}$ be surface rates per mole of sites. A well-mixed gas–surface model has

```{math}
:label: eq-mixed-rate-bases
V_{\rm g}\dot{\mathbf c}_{\rm g}
=Q_{\rm in}\mathbf c_{\rm g}^{\rm in}-Q_{\rm out}\mathbf c_{\rm g}
+V_{\rm g}\mathbf M_{\rm h}\mathbf r_{\rm h}
+N_s\mathbf M_{{\rm g},{\rm s}}\mathbf r_{\rm s},
\qquad
\dot{\mathbf c}_*=\mathbf M_*\mathbf r_{\rm s}.
```

The homogeneous source is already concentration/time after dividing by gas volume. The surface source needs the site-to-gas conversion $N_s/V_{\rm g}$. Do not apply a catalytic site-density factor to homogeneous rates.

For gas-only chemistry, omit the surface inventory, $\mathbf M_*$ and the surface rate block. For a surface-only catalytic mechanism, omit the homogeneous rate block. Mixed chemistry can contain both.

## Independent modeling choices

| Choice | Options | What it changes |
|---|---|---|
| Phases | Gas only, gas + surface, other declared phases | State layout, rate activities and storage factors |
| Geometry | One point, well mixed, spatial grid | Whether a spatial transport operator exists |
| Flow | Closed, prescribed inlet/outlet, pressure-controlled | Inventory exchange and flow closure |
| Local treatment | Dynamic states, selected algebraic constraints | ODE versus DAE and the required initialization |
| Numerics | Coordinates, integration, spatial scheme, tolerances | Approximation and solution procedure |

A **CSTR is spatially lumped but open**. It has flow terms even though it has no resolved axial advection or dispersion. A **closed batch reactor** has neither inlet/outlet exchange nor spatial transport.

## Structure and numerical coordinates

Stoichiometric SVD applies to the declared mechanism regardless of phase. Its species range describes chemical changes and its left null space describes chemical invariants. Open-system flow can change those inventories. Surface-specific constraints are used only when a surface exists.

Continue with [stoichiometry](stoichiometry.md), the [reactor balances](reactors.md) or the [gas-only example](examples/gas_phase.md). The [implementation map](implementation.md) distinguishes the generic formulation from specialized existing wrappers.
