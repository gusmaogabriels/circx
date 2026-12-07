(notation)=
# Notation

Bold lowercase is a vector. Bold uppercase is a matrix. A dot is a time derivative, $\mathsf T$ denotes a transpose, and “in” labels an inlet. Stoichiometric matrices have species rows and directed-step columns. Upright superscripts $\mathrm R$ and $\mathrm N$ identify the retained range and complementary null-space blocks of an SVD.

**CSTR:** continuously stirred tank reactor · **PFR:** plug-flow reactor · **PDE:** partial differential equation · **MOL:** method of lines · **PSSH:** pseudo-steady-state hypothesis · **SVD:** singular-value decomposition · **MKM:** microkinetic model.

| Symbol | Meaning | Shape / units in this guide |
| --- | --- | --- |
| $\mathbf c_{\mathrm g},\mathbf c_*$ | Local gas concentration and surface site fractions, including vacant sites | ng and n* vectors · mol / gas-volume and dimensionless |
| $\mathbf a$ | Activities used by the rate law | Specified standard-state convention |
| $\mathbf C_{\mathrm g},\mathbf C_*$ | States at N evolving cells, one cell per row | N × ng and N × n* |
| $\mathbf M,\mathbf M_{\mathrm g},\mathbf M_*$ | Full, gas and surface stoichiometric matrices | (ng + n*) × nr, ng × nr, n* × nr |
| $\mathbf n,\mathbf R^{(a)}$ | Species inventories and total directional reaction extents per time for group $a$ | mol and mol reaction / s |
| $\mathbf M_{\rm h},\mathbf r_{\rm h}$ | Homogeneous stoichiometric matrix and rates | $n_g\times n_{r,h}$ and mol reaction / gas-volume / time |
| $\mathbf r_{\rm s}$ | Surface directional rates | mol reaction / mol sites / time |
| $\mathbf r,\mathbf R$ | Local rate vector and grid rate matrix in the surface chapters | $n_r$ and $N\times n_r$ · mol reaction / mol sites / time |
| $\mathbf p,T$ | Kinetic / thermochemical parameters and temperature | Model-dependent parameters · kelvin |
| $\mathbf F,W,a_s$ | Molar flow, catalyst mass and site density per catalyst mass | mol / s · kg catalyst · mol sites / kg catalyst |
| $V_{\mathrm g},N_s,Q$ | Gas volume, total site inventory and volumetric flow | m³ · mol sites · m³ / s |
| $z,t,u,\varepsilon_b$ | Axial coordinate, time, superficial velocity and bed void fraction | m · s · m / s · dimensionless |
| $D_s,\mathbf D$ | Axial dispersion coefficient and its species-diagonal matrix | m² / s · ng × ng |
| $\rho_s,\kappa$ | Sites per bulk bed volume and gas-source conversion ρs/εb | mol sites / m³ bulk and mol sites / m³ gas |
| $\mathbf D_z,\mathbf D_{zz}$ | Spatial derivative matrices after boundary treatment | N × N in the illustrated cell form |
| $\mathbf U^{\mathrm{R}},\mathbf U^{\mathrm{N}}$ | Species range and left-null bases | Orthonormal columns in species space |
| $\mathbf V^{\mathrm{R}},\mathbf V^{\mathrm{N}}$ | Reaction row-space and right-null bases | Orthonormal columns in reaction space |
| $\mathbf q,\mathbf g$ | Reduced coordinates and constraint. Surface-specific in the PSSH chapters | Determined by the chosen rank and constraint |
| $\operatorname{vec}_{\rm row}(\mathbf C)$ | Stack all rows into a single vector | Used to pass grid states to an ODE solver |
