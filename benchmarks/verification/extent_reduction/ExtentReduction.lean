import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Finite-window transport balances, exact rate lumps, and two continuous-time
    reference cases for CIRCX. The linear maps may be rectangular matrices.
    The interval proofs quantify over solutions of the full differential laws. -/
namespace ExtentReduction

section Balance
variable {V W U : Type*} [AddCommGroup V] [Module ℝ V]
  [AddCommGroup W] [Module ℝ W] [AddCommGroup U] [Module ℝ U]

theorem corrected_production (M : V →ₗ[ℝ] W) (ξ : V) {change flow : W}
    (balance : change = flow + M ξ) : change - flow = M ξ := by
  rw [balance, add_comm, add_sub_cancel_right]

theorem indistinguishable_iff (M : V →ₗ[ℝ] W) (flow : W) (a b : V) :
    flow + M a = flow + M b ↔ M (a - b) = 0 := by
  rw [map_sub, sub_eq_zero, add_right_inj]

theorem exact_lump_iff (M : V →ₗ[ℝ] W) (C : U →ₗ[ℝ] V) (flow : W) (r : V) (q : U) :
    flow + M r = flow + (M.comp C) q ↔ M (r - C q) = 0 :=
  indistinguishable_iff M flow r (C q)

theorem parallel_rates (m₁ m₂ m₃ : W) (q : ℝ) :
    q • m₁ + (2*q) • m₂ + (3*q) • m₃ =
    q • (m₁ + (2:ℝ) • m₂ + (3:ℝ) • m₃) := by
  simp only [smul_add, smul_smul, mul_comm q]

theorem three_rates_two_extents (m₁ m₂ m₃ : W) (a b : ℝ) :
    a • m₁ + b • m₂ + (a+b) • m₃ =
    a • (m₁+m₃) + b • (m₂+m₃) := by
  rw [add_smul, smul_add, smul_add]
  abel

/-- A change hidden at training feed u=0 alters the true source at another feed. -/
theorem feed_dependent_residual (m₁ m₂ m₃ : W) (a b κ u : ℝ) :
    (a • m₁ + b • m₂ + (a+b+κ*u) • m₃) -
      (a • (m₁+m₃) + b • (m₂+m₃)) = (κ*u) • m₃ := by
  rw [← three_rates_two_extents, add_smul]
  abel

end Balance

/-- A zero measured minor and a nonzero transport-corrected minor on two windows. -/
theorem transport_minors :
    (1/2 : ℚ)*(1/5)-(1/2)*(1/5) = 0 ∧
    ((1/2 : ℚ)-(-1/2))*(1/5-(-4/5)) -
      (1/2-(-5/2))*(1/5-(-19/5)) = -11 := by
  constructor <;> norm_num

/-- A continuous solution of x' = k(a-x), started below the root, stays
    between its initial value and the root at every time in the interval. -/
theorem relaxation_interval (x : ℝ → ℝ) {a k T : ℝ} (hk : 0 ≤ k)
    (h₀ : x 0 ≤ a)
    (hx : ∀ s ∈ Set.Icc 0 T, HasDerivAt x (k*(a-x s)) s) :
    ∀ t ∈ Set.Icc 0 T, x 0 ≤ x t ∧ x t ≤ a := by
  let E := fun s => (x s-a)^2
  have hE : ∀ s ∈ Set.Icc 0 T, HasDerivAt E (-2*k*(x s-a)^2) s := by
    intro s hs
    have hh := ((hx s hs).sub_const a).pow 2
    convert hh using 1
    simp [E]
    ring
  have decreasing : AntitoneOn E (Set.Icc 0 T) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc 0 T)
    · exact fun s hs => (hE s hs).continuousAt.continuousWithinAt
    · exact fun s hs => (hE s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      rw [(hE s (interior_subset hs)).deriv]
      exact mul_nonpos_of_nonpos_of_nonneg (by linarith) (sq_nonneg _)
  have below : ∀ t ∈ Set.Icc 0 T, x t ≤ a := by
    intro t ht
    by_contra! above
    have hc : ContinuousOn x (Set.Icc 0 t) := fun s hs =>
      (hx s ⟨hs.1, le_trans hs.2 ht.2⟩).continuousAt.continuousWithinAt
    obtain ⟨s, hs, heq⟩ := intermediate_value_Icc ht.1 hc ⟨h₀, above.le⟩
    have bound := decreasing ⟨hs.1, le_trans hs.2 ht.2⟩ ht hs.2
    change (x t-a)^2 ≤ (x s-a)^2 at bound
    rw [heq, sub_self, zero_pow (by decide : 2 ≠ 0)] at bound
    nlinarith [sq_pos_of_pos (sub_pos.mpr above)]
  have increasing : MonotoneOn x (Set.Icc 0 T) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
    · exact fun s hs => (hx s hs).continuousAt.continuousWithinAt
    · exact fun s hs => (hx s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      rw [(hx s (interior_subset hs)).deriv]
      exact mul_nonneg hk (sub_nonneg.mpr (below s (interior_subset hs)))
  intro t ht
  exact ⟨increasing ⟨le_rfl, le_trans ht.1 ht.2⟩ ht ht.1, below t ht⟩

/-- Feed q enters A, and A ⇌ B has both rate constants k. QE assigns half the
    total to B. For equal initial inventories its error is at most q/(4k). -/
theorem qe_species_error (A B : ℝ → ℝ) {q k T : ℝ} (hq : 0 ≤ q) (hk : 0 < k)
    (same : A 0 = B 0)
    (hA : ∀ s ∈ Set.Icc 0 T, HasDerivAt A (q-k*(A s-B s)) s)
    (hB : ∀ s ∈ Set.Icc 0 T, HasDerivAt B (k*(A s-B s)) s)
    {t : ℝ} (ht : t ∈ Set.Icc 0 T) :
    0 ≤ (A t+B t)/2-B t ∧ (A t+B t)/2-B t ≤ q/(4*k) := by
  let d := fun s => A s-B s
  have h0 : d 0 = 0 := by simp [d, same]
  have den : 0 < 2*k := by linarith
  have target : 2*k*(q/(2*k)) = q := by field_simp
  have hd : ∀ s ∈ Set.Icc 0 T, HasDerivAt d (2*k*(q/(2*k)-d s)) s := by
    intro s hs
    convert (hA s hs).sub (hB s hs) using 1
    dsimp [d]
    rw [mul_sub, target]
    ring
  have hinit : d 0 ≤ q/(2*k) := by rw [h0]; exact div_nonneg hq den.le
  obtain ⟨low, high⟩ := relaxation_interval d den.le hinit hd t ht
  rw [h0] at low
  dsimp [d] at low high
  have h4 : 0 < 4*k := by linarith
  exact ⟨by linarith, (le_div_iff₀ h4).mpr (by nlinarith [(le_div_iff₀ den).mp high])⟩

/-- Constant feed a*k, first-order consumption k*x, consistent initialization. -/
theorem pssh_exact (x : ℝ → ℝ) {a k T : ℝ} (hk : 0 < k) (start : x 0 = a)
    (hx : ∀ s ∈ Set.Icc 0 T, HasDerivAt x (k*(a-x s)) s)
    {t : ℝ} (ht : t ∈ Set.Icc 0 T) : x t = a := by
  obtain ⟨lo, hi⟩ := relaxation_interval x hk.le start.le hx t ht
  exact le_antisymm hi (start ▸ lo)

/-- After an upward feed step the PSSH root can jump by the entire change
    in root value while the finite-rate inventory remains continuous. -/
theorem pssh_front_bound (x : ℝ → ℝ) {old new k T : ℝ} (hk : 0 < k)
    (start : x 0 = old) (step : old ≤ new)
    (hx : ∀ s ∈ Set.Icc 0 T, HasDerivAt x (k*(new-x s)) s)
    {t : ℝ} (ht : t ∈ Set.Icc 0 T) :
    0 ≤ new-x t ∧ new-x t ≤ new-old := by
  obtain ⟨lo, hi⟩ := relaxation_interval x hk.le (start.trans_le step) hx t ht
  rw [start] at lo
  constructor <;> linarith

-- Adding the two balances eliminates the internal flux, even if it is time-dependent.
theorem pair_total (A B flux : ℝ → ℝ) {q T : ℝ}
    (hA : ∀ s ∈ Set.Icc 0 T, HasDerivAt A (q-flux s) s)
    (hB : ∀ s ∈ Set.Icc 0 T, HasDerivAt B (flux s) s)
    {t : ℝ} (ht : t ∈ Set.Icc 0 T) : A t+B t = A 0+B 0+q*t := by
  rcases eq_or_lt_of_le ht.1 with heq | hpos
  · rw [← heq]; ring
  let f := fun s => A s+B s
  have hf : ∀ s ∈ Set.Icc 0 t, HasDerivAt f q s := by
    intro s hs
    have h : s ∈ Set.Icc 0 T := ⟨hs.1, le_trans hs.2 ht.2⟩
    convert (hA s h).add (hB s h) using 1
    ring
  obtain ⟨_, _, hslope⟩ := exists_hasDerivAt_eq_slope f (fun _ => q) hpos
    (fun s hs => (hf s hs).continuousAt.continuousWithinAt)
    (fun s hs => hf s ⟨hs.1.le,hs.2.le⟩)
  dsimp [f] at hslope
  rw [sub_zero] at hslope
  linarith [(eq_div_iff hpos.ne').mp hslope]

/-- Product error after a feed step equals the inventory filled in intermediate C. -/
theorem pssh_product_error (C P : ℝ → ℝ) {feed k T : ℝ}
    (hC : ∀ s ∈ Set.Icc 0 T, HasDerivAt C (feed-k*C s) s)
    (hP : ∀ s ∈ Set.Icc 0 T, HasDerivAt P (k*C s) s)
    {t : ℝ} (ht : t ∈ Set.Icc 0 T) :
    (P 0 + feed*t) - P t = C t-C 0 := by
  linarith [pair_total C P (fun s => k*C s) hC hP ht]

/-- On the zero-sum subspace of A ⇌ B ⇌ C, the chain's dissipation
    dominates the total squared deviation from the instantaneous mean. -/
theorem chain_gap (a b c : ℝ) (pool : a+b+c=0) :
    a^2+b^2+c^2 ≤ (a-b)^2+(b-c)^2 := by
  have hc : c = -(a+b) := by linarith
  rw [hc]
  nlinarith [sq_nonneg b]

theorem chain_dissipation (a b c k : ℝ) (pool : a+b+c=0) (hk : 0 ≤ k) :
    a*(-k*(a-b)) + b*(k*(a-b)-k*(b-c)) + c*(k*(b-c))
      ≤ -k*(a^2+b^2+c^2) := by
  nlinarith [mul_nonneg hk (sub_nonneg.mpr (chain_gap a b c pool))]

private theorem forced_mode (x : ℝ → ℝ) {q k T : ℝ} (hq : 0 ≤ q) (hk : 0 < k)
    (start : x 0 = 0)
    (h : ∀ s ∈ Set.Icc 0 T, HasDerivAt x (q-k*x s) s)
    {t : ℝ} (ht : t ∈ Set.Icc 0 T) : 0 ≤ x t ∧ x t ≤ q/k := by
  have law : ∀ s ∈ Set.Icc 0 T, HasDerivAt x (k*(q/k-x s)) s := by
    intro s hs
    rw [mul_sub, show k*(q/k) = q by field_simp]
    exact h s hs
  have low : x 0 ≤ q/k := by rw [start]; exact div_nonneg hq hk.le
  simpa only [start] using relaxation_interval x hk.le low law t ht

/-- Two reversible steps with a shared intermediate under a feed into A.
    Both independent departures from the QE pool are bounded at every time. -/
theorem chain_forced_modes (A B C : ℝ → ℝ) {q k T : ℝ} (hq : 0 ≤ q) (hk : 0 < k)
    (hab : A 0 = B 0) (hbc : B 0 = C 0)
    (hA : ∀ s ∈ Set.Icc 0 T, HasDerivAt A (q-k*(A s-B s)) s)
    (hB : ∀ s ∈ Set.Icc 0 T, HasDerivAt B (k*(A s-B s)-k*(B s-C s)) s)
    (hC : ∀ s ∈ Set.Icc 0 T, HasDerivAt C (k*(B s-C s)) s)
    {t : ℝ} (ht : t ∈ Set.Icc 0 T) :
    (0 ≤ A t-C t ∧ A t-C t ≤ q/k) ∧
    (0 ≤ A t-2*B t+C t ∧ A t-2*B t+C t ≤ q/(3*k)) := by
  constructor
  · apply forced_mode (fun s => A s-C s) hq hk (by dsimp; linarith) _ ht
    intro s hs
    convert (hA s hs).sub (hC s hs) using 1
    ring
  · apply forced_mode (fun s => A s-2*B s+C s) hq (show 0 < 3*k by linarith)
      (by dsimp; linarith) _ ht
    intro s hs
    convert ((hA s hs).sub ((hB s hs).const_mul 2)).add (hC s hs) using 1
    ring

end ExtentReduction

#print axioms ExtentReduction.corrected_production
#print axioms ExtentReduction.indistinguishable_iff
#print axioms ExtentReduction.exact_lump_iff
#print axioms ExtentReduction.parallel_rates
#print axioms ExtentReduction.three_rates_two_extents
#print axioms ExtentReduction.relaxation_interval
#print axioms ExtentReduction.qe_species_error
#print axioms ExtentReduction.pssh_exact
#print axioms ExtentReduction.pssh_front_bound
#print axioms ExtentReduction.pair_total
#print axioms ExtentReduction.pssh_product_error
#print axioms ExtentReduction.chain_gap
#print axioms ExtentReduction.chain_dissipation
#print axioms ExtentReduction.chain_forced_modes
#print axioms ExtentReduction.transport_minors
#print axioms ExtentReduction.feed_dependent_residual
