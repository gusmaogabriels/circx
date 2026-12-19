# Equations, states and constraints

The general mathematical object is a state and a set of equations. Gas/surface
labels belong to a particular application. In mechanics the same state vector
could contain displacement and velocity. In control it could contain dynamic
states and an actuator model.

## Ordinary differential equations

```{math}
:label: eq-general-ode
\dot{\mathbf y}=\mathbf f(t,\mathbf y,\mathbf p),\qquad
\mathbf y(t_0)=\mathbf y_0.
```

Every supplied coordinate evolves. The current generic fixed-grid callback
integrator implements this form. A right-hand side may combine several coupled
operators, such as local dynamics, transport and external forcing. The choice
of operators is a modeling decision, not a requirement to use stoichiometry.

An inequality such as $\mathbf y\geq0$ is application-specific. Mechanical
velocity and displacement can be negative. Admissibility should be supplied by
the model rather than inferred from a variable's position in the state vector.

## Algebraic roots

```{math}
:label: eq-general-algebraic
\mathbf G(\mathbf z,\mathbf p)=\mathbf0.
```

For a selected regular root, circx's implicit-root primitive can carry the
constraint into derivatives. The root algorithm and branch selection are
provided separately. A small residual does not itself bound the error when the
Jacobian is ill-conditioned.

## Coupled differential and algebraic states

```{math}
:label: eq-general-semiexplicit
\dot{\mathbf x}=\mathbf f(t,\mathbf x,\mathbf z,\mathbf p),\qquad
\mathbf0=\mathbf g(t,\mathbf x,\mathbf z,\mathbf p).
```

Here $\mathbf x$ evolves while $\mathbf z$ obeys a constraint. A consistent
initial state must satisfy the constraint. The regular index-one construction
requires a nonsingular $\mathbf g_{\mathbf z}$ in the selected coordinates.
The Python `DAEProblem` interface solves the differential balances and
algebraic rows together at each backward-Euler endpoint. See the
[interface guide](interface.md) for the consistent-initialization contract.
Singular or higher-index problems need additional treatment.

Surface PSSH is one application of this structure. It is not the definition of
all constraints. Likewise, declaring an inequality predicate is not the same
as solving an algebraic equality. A predicate can reject a state without
constructing its correction.

A more general residual form is

```{math}
:label: eq-general-dae-residual
\mathbf F(t,\mathbf y,\dot{\mathbf y},\mathbf p)=\mathbf0.
```

The documentation uses this as a mathematical family. The current callback
integrator does not accept arbitrary residual-form DAEs or arbitrary mass
matrices. Existing application adapters and implicit primitives do not imply
that a fully general DAE driver is already available.

## Spatial models

A spatial discretization can produce an ODE or DAE in time. For example,
diffusion and advection matrices can enter $\mathbf f$ together with local
dynamics. The state shape, initial field, boundary closure and coefficients
must be specified before time integration.

circx currently has specialized TCAT transport adapters. A general PDE front
end, mesh language or automatic boundary-condition system is not implied by
the existence of those adapters. Both spatial and temporal refinement matter.

## Observations are separate from states

```{math}
:label: eq-general-observation
\widehat{\mathbf d}=\mathcal H(\{\mathbf y(t_i)\},\mathbf p).
```

An observation operator may select, combine or average hidden states. A good
fit to its output does not establish that every hidden trajectory or parameter
is identifiable. Keep the observation, noise model and objective separate from
the forward equations.
