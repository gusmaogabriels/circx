# When does a proposed reduction preserve a reactor trajectory?

The three questions have different answers. A relation among named rates can
preserve species production exactly. Quasi-equilibrium (QE) can give a bounded
trajectory error at finite exchange speed. A pseudo-steady-state hypothesis
(PSSH) can be exact during one feed segment and lose a finite amount of product
in the next. The examples below use species inventories in mol, feeds in mol/s
and first-order rate constants in $\mathrm{s}^{-1}$.

## 1. What does subtracting transport recover?

For one finite volume, integrate its full species balance over the same time
window as the measurements. With signed inward transport and fixed stoichiometry,

$$
\Delta\mathbf n-\Delta\mathbf n_{\rm tr}=\mathbf M\,\Delta\boldsymbol\xi .
$$

To see how omitting flow can create a spurious lump, take two independent
chemical sources with $\mathbf M=\mathbf I_2$. Let them add $(1,3)$ and $(4,1)$
mol in successive windows. Suppose measured accumulation is $(1/2,1/2)$ and
$(1/5,1/5)$ mol. Both raw rows point in the same direction. Their determinant
is zero. Subtract the known net flows $(-1/2,-5/2)$ and $(-19/5,-4/5)$ mol.
The corrected rows have determinant $1\times 1-3\times 4=-11$, so there are two
independent chemical directions.

For general $\mathbf M$, two extent vectors produce the same corrected change
exactly when their difference lies in $\ker\mathbf M$. This follows by
subtracting their two balances. Equal extra turnover in a forward and reverse
pair is one such difference. Individual extents require further rate laws,
measurements or constraints. If the solver already integrates each elementary
rate, its extent is chemical by construction.

## 2. Which rate lumps are exact?

Let $\mathbf r$ contain the original rates and $\mathbf q$ the retained rates.
At the same physical state, time, parameters and forcing, the full and lumped
species vector fields coincide exactly when

$$
\mathbf M(\mathbf r-\mathbf C\mathbf q)=\mathbf 0 .
$$

Both vector fields contain the same transport. Subtract them to obtain the
criterion. If it holds throughout the reachable domain, the same initial state
and uniqueness of the initial-value problem give the same trajectory. Equality
also holds for a fixed common observation map on those species. An isotope
sensor that sees directional exchange needs its own output check. Agreement
of parameter derivatives requires equality in a parameter neighborhood and
differentiability there.

**Three parallel elementary routes.** Let $A$ form $B$, $C$ and $D$ in separate
first-order steps with rate constants $k$, $2k$, and $3k$. One named rate
$q=k n_A$ gives all three rates. The effective column is
$\boldsymbol\nu_1+2\boldsymbol\nu_2+3\boldsymbol\nu_3$. Multiplying it by
$q$ reproduces every individual species balance for any feed. All three routes
in this example are irreversible. Their exact lump therefore gives no basis
for imposing a reversible equilibrium condition.

**A broader combination.** Suppose two retained rates are $a$ and $b$, and
the third satisfies $r_3=a+b$. The effective columns are
$\boldsymbol\nu_1+\boldsymbol\nu_3$ and
$\boldsymbol\nu_2+\boldsymbol\nu_3$. Expanding the two matrix products
proves equality without requiring a proportional pair. For a counterexample
to inference from one training feed, suppose the true law is
$r_3=a+b+\kappa u$, with $u$ a controlled input. Every training point at
$u=0$ fits the proposed lump exactly. Switching to $u=1$ causes an immediate
source error $\kappa\boldsymbol\nu_3$ wherever that column and $\kappa$ are
nonzero.

## 3. How accurate is QE under flow?

Feed $A$ at constant $q\geq0$ into an $A\rightleftharpoons B$ pool. Both rate
constants are $k>0$ and initially $A=B$. Here the species letters denote molar
inventories. Adding the balances gives $A+B=A(0)+B(0)+qt$. Subtracting them,
with $d=A-B$, gives

$$
\dot d=q-2kd,\qquad d(0)=0 .
$$

QE divides the total pool equally. Solving the scalar equation gives its exact
error in either species for every $t\geq0$,

$$
|B_{\rm QE}(t)-B(t)|=\frac{q}{4k}\bigl(1-e^{-2kt}\bigr).
$$

The sharp uniform bound is $q/(4k)$. A species allowance $\epsilon>0$ thus
requires $k\geq q/(4\epsilon)$ for an arbitrarily long segment with this
initialization. With $q=1$ and $k=500$, the bound is $0.0005$ mol.
The feed-sensitivity error is at most $1/(4k)$ seconds when initial
inventories and $k$ are held fixed. The Lean proof of the state bound uses
the differential laws and the invariant interval $0\leq d\leq q/(2k)$.
It does not depend on the time grid or on evaluating an exponential numerically.

**Two reversible steps sharing an intermediate.** Feed $A$ into
$A\rightleftharpoons B\rightleftharpoons C$ with both directions of both
steps at rate constant $k$. Start with equal inventories. Two independent
departures from the equal-pool QE state are $u=A-C$ and $v=A-2B+C$.
Their balances are $\dot u=q-ku$ and $\dot v=q-3kv$. Thus
$0\leq u\leq q/k$ and $0\leq v\leq q/(3k)$ for the entire segment.
Writing $\bar n=(A+B+C)/3$, the three deviations are
$(u/2+v/6,-v/3,-u/2+v/6)$. It follows that the error in every species is at
most $5q/(9k)$ mol. Both modes must be considered when selecting both steps.

## 4. When does PSSH miss product?

Feed a well-mixed inventory $C$ at rate $s$ and let it react irreversibly to
product $P$ at rate $kC$. Its balance is $\dot C=s-kC$. If $s$ is constant
and $C(0)=s/k$, PSSH is exact. The chemical source for $C$ is $-s$ even though
its accumulation vanishes.

Now increase the feed from $s_0$ to $s_1>s_0$ at time zero, starting at the
old root. PSSH immediately assigns $C_{\rm PSSH}=s_1/k$. The full inventory
is continuous. Its error has the exact magnitude

$$
C_{\rm PSSH}-C(t)=\frac{s_1-s_0}{k}e^{-kt}.
$$

Adding the balances for $C$ and $P$ gives a second result. If the reduced model
starts with the same $P(0)$ and produces $P$ at rate $s_1$, its excess product is

$$
P_{\rm PSSH}(t)-P(t)=C(t)-C(0)
  =\frac{s_1-s_0}{k}\bigl(1-e^{-kt}\bigr).
$$

For a switch from 1 to 2 mol/s with $k=250$, PSSH initially misses $0.004$ mol
of intermediate inventory. At 0.04 s its error in $C$ is below
$0.0000002$ mol, while excess product exceeds $0.00399$ mol. The local PSSH
screen passes at this later time. The product balance still records the
inventory filled during the transient. A solver that keeps the full balance
through the front and transfers the accumulated inventories at a switch
can be checked against both formulas.

## What has been verified?

The Lean file checks the balance cancellation and kernel criterion, both
multirate identities, continuous-time QE bounds for the pair and chain, the
constant-feed PSSH result, the feed-step inventory bound and the product
error identity. The exponential expressions above give independent closed-form
solutions of the same equations. The JAX tests compare the circx partition
with these predictions, including the post-switch case where a local check
passes after cumulative product has diverged.

To repeat the formal check from the repository root with the Lean toolchain
manager installed, run

```sh
git clone --depth 1 --branch v4.19.0 https://github.com/leanprover-community/mathlib4.git build/mathlib4
bash benchmarks/verification/extent_reduction/check.sh build/mathlib4
```

Run `python -m pytest -q tests/test_extent_reduction.py tests/test_extent_proof_cases.py`
against the installed circx candidate for the implementation comparisons.
Transferring these bounds to another reactor requires its own kinetics,
transport, forcing and consistent initial conditions. For an inverse problem,
check the coupled fields, observations and sensitivities over the switching schedule.
