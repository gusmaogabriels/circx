(reactors)=
# Reactor balances

Choose the phases and rate basis first, then add the reactor balance. The equations below assume constant storage volumes and capacities unless explicitly stated otherwise.

## Gas-only closed batch

A homogeneous mechanism has only gas concentrations and directional rates per gas volume:

```{math}
:label: eq-gas-batch
\dot{\mathbf c}_{\rm g}=\mathbf M_{\rm h}\mathbf r_{\rm h}(\mathbf c_{\rm g},\mathbf p,T).
```

There is no spatial operator, flow term, surface state or PSSH root. Supply the initial gas composition and temperature model. Constant volume does not imply constant pressure when a reaction changes total gas moles.

## Gas-only CSTR

Perfect mixing makes the outlet composition equal to the reactor composition:

```{math}
:label: eq-gas-cstr
V_{\rm g}\dot{\mathbf c}_{\rm g}
=Q_{\rm in}\mathbf c_{\rm g}^{\rm in}-Q_{\rm out}\mathbf c_{\rm g}
+V_{\rm g}\mathbf M_{\rm h}\mathbf r_{\rm h}.
```

For equal flows $Q_{\rm in}=Q_{\rm out}=Q$, constant volume and $\tau=V_{\rm g}/Q$,

```{math}
:label: eq-gas-cstr-residence
\dot{\mathbf c}_{\rm g}=\frac{\mathbf c_{\rm g}^{\rm in}-\mathbf c_{\rm g}}{\tau}
+\mathbf M_{\rm h}\mathbf r_{\rm h}.
```

This has no **resolved spatial transport**, but it still has inlet/outlet exchange. The zero-flow limit gives the closed batch balance. A steady CSTR sets the time derivative to zero. Equal flows require a compatible pressure/volume closure and are not universal for gas reactions.

The [reversible gas-phase example](examples/gas_phase.md) uses $A\rightleftharpoons B$, for which total gas moles are conserved and equal flows are consistent with a constant-temperature, constant-pressure, constant-volume experiment.

## One catalytic point with clamped gas

If the gas is prescribed, only the surface evolves:

```{math}
:label: eq-clamped-surface
\mathbf c_{\rm g}(t)\text{ prescribed},\qquad
\dot{\mathbf c}_*=\mathbf M_*\mathbf r_{\rm s}(\mathbf c_{\rm g},\mathbf c_*,\mathbf p,T).
```

Supply the initial surface state and site capacities. A stationary surface instead satisfies $\mathbf M_*\mathbf r_{\rm s}=0$ and the site balances. This is a surface model, not the definition of a general single-point reactor.

## Gas and surface in a batch reactor or CSTR

Add the catalytic source to the gas balance and a surface balance:

```{math}
:label: eq-catalytic-cstr
V_{\rm g}\dot{\mathbf c}_{\rm g}
=Q_{\rm in}\mathbf c_{\rm g}^{\rm in}-Q_{\rm out}\mathbf c_{\rm g}
+V_{\rm g}\mathbf M_{\rm h}\mathbf r_{\rm h}
+N_s\mathbf M_{{\rm g},{\rm s}}\mathbf r_{\rm s},
\qquad\dot{\mathbf c}_*=\mathbf M_*\mathbf r_{\rm s}.
```

Set both flows to zero for closed batch. Omit the homogeneous source if that chemistry is absent. PSSH replaces selected surface dynamics with an algebraic constraint and requires separate justification in a transient experiment.

## Steady PFR

For homogeneous chemistry, use reactor volume $V$ as the axial integration coordinate:

```{math}
:label: eq-homogeneous-pfr
\frac{d\mathbf F}{dV}=\mathbf M_{\rm h}\mathbf r_{\rm h},\qquad
\mathbf c_{\rm g}=\frac{P}{R_{\rm gas}T}\frac{\mathbf F}{\mathbf 1^T\mathbf F}.
```

Here $\mathbf F$ is gas molar flow. The concentration relation assumes an ideal gas with a declared temperature and pressure. A gas-only PFR needs no surface root.

For a catalytic PFR with surface rates per mole of sites, catalyst mass $W$ is a useful coordinate:

```{math}
:label: eq-catalytic-pfr
\frac{d\mathbf F}{dW}=a_s\mathbf M_{{\rm g},{\rm s}}\mathbf r_{\rm s},\qquad
\mathbf M_*\mathbf r_{\rm s}=\mathbf0.
```

$a_s$ is mol sites per catalyst mass. A fully steady immobile surface has zero accumulation. In a transient reactor, imposing this root is an additional PSSH approximation. Supply inlet molar flows and a physically admissible surface branch. Adding axial dispersion generally gives a boundary-value problem instead of an inlet-only march.

## Transient axial PDE

A porous bed can contain both homogeneous gas reactions and surface chemistry:

```{math}
:label: eq-general-axial-pde
\varepsilon_b\partial_t\mathbf c_{\rm g}
=\partial_z(\varepsilon_b\mathbf D\partial_z\mathbf c_{\rm g})
-\partial_z(u\mathbf c_{\rm g})
+\varepsilon_b\mathbf M_{\rm h}\mathbf r_{\rm h}
+\rho_s\mathbf M_{{\rm g},{\rm s}}\mathbf r_{\rm s}.
```

When a surface exists, also evolve $\partial_t\mathbf c_*=\mathbf M_*\mathbf r_{\rm s}$ or impose a qualified algebraic reduction. For gas-only chemistry, omit the last source and the entire surface state. A homogeneous empty tube can take $\varepsilon_b=1$.

Initial fields, inlet history, outlet closure and a velocity model are part of the problem. [The transport chapter](transport.md) expands and discretizes this balance.

## Model summary

| Model | Evolution coordinate | Exchange/transport | Surface required? |
|---|---|---|---|
| Gas batch | Time | None | No |
| Gas CSTR | Time, or stationary root | Inlet and outlet | No |
| Clamped catalytic point | Time, or stationary root | Gas prescribed | Yes, by this model's definition |
| Catalytic batch/CSTR | Time | Optional inlet/outlet | Yes |
| Steady PFR | Axial volume, length or catalyst mass | Convection | Only for a heterogeneous mechanism |
| Transient PDE | Space and time | Advection and dispersion | Optional |

## Isothermal, fixed-pressure CSTR

The steady-state CSTR helper accepts inlet partial pressures in bar
(`gas_basis="partial_pressure_bar"`) or molar concentrations in mol m⁻³
(`gas_basis="concentration_mol_m3"`). Supply absolute reactor pressure `P`
in Pa, temperature in K, volume in m³ and the residence time `V/Q_in` in s,
where inlet volume flow is evaluated at reactor conditions. The sum of the
input species must match the specified total pressure or concentration.
Both physical bases account for the change of outlet flow caused by reaction.
The return value includes the outlet-to-inlet volumetric flow ratio.
Calls using the historical numerical convention retain `gas_basis="legacy"`.

For a pressure state in bar, a production rate in mol m⁻³ s⁻¹ contributes
`R*T/1e5` times that rate to the pressure derivative in bar s⁻¹. The optional
`circx[units]` dependency supplies `circx.units.dimension` and
`circx.units.pi_basis` for checking declared expressions and dimensionless
groups. Verify pressure and volume scale factors separately. A flow given in
sccm needs its reference pressure and temperature to determine molar flow.
