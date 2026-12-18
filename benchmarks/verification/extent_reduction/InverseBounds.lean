import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Conditional bounds for inverse comparisons. Use common parameter directions,
    observation coordinates and norms. A finite grid or a local optimizer alone
    does not establish the hypotheses on losses, curvature or feasible sets. -/
namespace InverseBounds

variable {E V : Type*} [SeminormedAddCommGroup E]

/-- Use one metric for both errors, e.g. fixed reference whitening. -/
theorem combined {a b c : E} {mesh reduction : ℝ}
    (hm : ‖b - a‖ ≤ mesh) (hr : ‖c - b‖ ≤ reduction) :
    ‖c - a‖ ≤ mesh + reduction := by
  have h := norm_add_le (c - b) (b - a)
  rw [sub_add_sub_cancel] at h
  linarith

/-- Relative errors in successive information factors compound. -/
theorem relative_combined {a b c : E} {m r : ℝ} (hr : 0 ≤ r)
    (mesh : ‖b - a‖ ≤ m * ‖a‖) (reduction : ‖c - b‖ ≤ r * ‖b‖) :
    ‖c - a‖ ≤ (m + r + m*r) * ‖a‖ := by
  have hb : ‖b‖ ≤ (1 + m) * ‖a‖ := by linarith [norm_sub_norm_le b a]
  linarith [combined mesh reduction, mul_le_mul_of_nonneg_left hb hr]

/-- The local standard error of a scalar target is the sharp bound on its
    differential relative to the information factor. For a vector of targets
    one may take any fixed linear contrast. V includes nuisance directions. -/
def TargetSE (A : V → E) (g : V → ℝ) (s : ℝ) : Prop :=
  IsLeast {t : ℝ | 0 ≤ t ∧ ∀ v, |g v| ≤ t * ‖A v‖} s

theorem null_obstruction {A : V → E} {g : V → ℝ} {v : V} (hn : ‖A v‖ = 0)
    (hg : g v ≠ 0) (s : ℝ) : ¬ TargetSE A g s := by
  intro h
  have hv := h.1.2 v
  rw [hn, mul_zero] at hv
  exact not_le_of_gt (abs_pos.mpr hg) hv

/-- Relative control strictly below one preserves the exact null space,
    even for a rank-deficient reference. A numerical cutoff can still move. -/
theorem same_null {A B : V → E} {ε : ℝ} (small : ε < 1)
    (factor : ∀ v, ‖B v - A v‖ ≤ ε * ‖A v‖) (v : V) :
    ‖A v‖ = 0 ↔ ‖B v‖ = 0 := by
  have hh := factor v
  constructor
  · intro h
    rw [h, mul_zero] at hh
    linarith [norm_nonneg (B v), norm_sub_norm_le (B v) (A v)]
  · intro h
    have hl := norm_sub_norm_le (A v) (B v)
    rw [norm_sub_rev] at hl
    by_contra hn
    have pos := lt_of_le_of_ne (norm_nonneg (A v)) (Ne.symm hn)
    linarith [mul_lt_mul_of_pos_right small pos]

/-- If the target differential changes after refitting, include its drift η.
    Factor control concerns expected information when A and B are Gaussian
    information factors. Observed curvature requires its own comparison. -/
theorem target_se {A B : V → E} {g h : V → ℝ} {s t ε η : ℝ}
    (ha : TargetSE A g s) (hb : TargetSE B h t)
    (he : 0 ≤ ε) (small : ε < 1) (hd : 0 ≤ η)
    (factor : ∀ v, ‖B v - A v‖ ≤ ε * ‖A v‖)
    (target : ∀ v, |h v - g v| ≤ η * ‖A v‖) :
    (s - η) / (1 + ε) ≤ t ∧ t ≤ (s + η) / (1 - ε) := by
  have hs := ha.1.1
  have ht := hb.1.1
  have pos : 0 < 1 - ε := sub_pos.mpr small
  constructor
  · have h₁ : 0 < 1 + ε := by linarith
    apply (div_le_iff₀ h₁).mpr
    suffices s ≤ t * (1 + ε) + η by linarith
    refine ha.2 ⟨add_nonneg (mul_nonneg ht h₁.le) hd, ?_⟩
    intro v
    have hu : ‖B v‖ ≤ (1 + ε) * ‖A v‖ := by
      linarith [factor v, norm_sub_norm_le (B v) (A v)]
    have hk := abs_sub_le (g v) (h v) 0
    rw [sub_zero, sub_zero, abs_sub_comm] at hk
    linarith [target v, hb.1.2 v, mul_le_mul_of_nonneg_left hu ht]
  · have hn := add_nonneg hs hd
    refine hb.2 ⟨div_nonneg hn pos.le, ?_⟩
    intro v
    have hl : (1 - ε) * ‖A v‖ ≤ ‖B v‖ := by
      have k := norm_sub_norm_le (A v) (B v)
      rw [norm_sub_rev] at k
      linarith [factor v]
    have hk := abs_sub_le (h v) (g v) 0
    rw [sub_zero, sub_zero] at hk
    have hu : |h v| ≤ (s + η) * ‖A v‖ := by linarith [ha.1.2 v, target v]
    rw [div_mul_eq_mul_div]
    apply (le_div_iff₀ pos).mpr
    linarith [mul_le_mul_of_nonneg_right hu pos.le, mul_le_mul_of_nonneg_left hl hn]

/-- A certified objective gap on a shared feasible set. Take V to be the
    subtype of feasible points, with a fixed anchor for a conditional fit. -/
def NearMin (f : V → ℝ) (x : V) (gap : ℝ) : Prop :=
  ∀ z, f x ≤ f z + gap

/-- In the fitted Hessian metric, ρ can be the Newton decrement if the
    directional quadratic lower model holds on the entire feasible set.
    This is an additional curvature hypothesis for each fit and profile. -/
theorem gap_from_lower_model {f : V → ℝ} {x : V} {μ ρ : ℝ}
    (pos : 0 < μ) (d : V → ℝ)
    (lower : ∀ z, f x - ρ * d z + μ/2 * (d z)^2 ≤ f z) :
    NearMin f x (ρ^2 / (2*μ)) := by
  intro z
  rw [← sub_le_iff_le_add']
  apply (le_div_iff₀ (show 0 < 2*μ by linarith)).mpr
  linarith [mul_le_mul_of_nonneg_left (lower z) pos.le, sq_nonneg (μ * d z - ρ)]

/-- Only cross-evaluations at the two fitted points are needed. -/
theorem minimum_drift {f g : V → ℝ} {x y : V} {δ τ : ℝ}
    (hx : NearMin f x τ) (hy : NearMin g y τ)
    (atx : |g x - f x| ≤ δ) (aty : |g y - f y| ≤ δ) :
    |g y - f x| ≤ δ + τ := by
  rw [abs_le]
  exact ⟨by linarith [(abs_le.mp aty).1, hx y], by linarith [(abs_le.mp atx).2, hy x]⟩

/-- Twice the excess negative log likelihood at one shared anchor. C is
    the common conditional domain. No interpolation between anchors follows. -/
theorem profile_drift {C : Type*} {f g : V → ℝ} (embed : C → V)
    {x y : V} {u v : C} {δ τ : ℝ}
    (hx : NearMin f x τ) (hy : NearMin g y τ)
    (hu : NearMin (f ∘ embed) u τ) (hv : NearMin (g ∘ embed) v τ)
    (atx : |g x - f x| ≤ δ) (aty : |g y - f y| ≤ δ)
    (atu : |g (embed u) - f (embed u)| ≤ δ) (atv : |g (embed v) - f (embed v)| ≤ δ) :
    |2*(g (embed v) - g y) - 2*(f (embed u) - f x)| ≤ 4*(δ + τ) := by
  obtain ⟨lo, hi⟩ := abs_le.mp (minimum_drift hx hy atx aty)
  obtain ⟨clo, chi⟩ := abs_le.mp (minimum_drift hu hv atu atv)
  simp only [Function.comp_apply] at clo chi
  rw [abs_le]
  constructor <;> linarith

/-- A quadratic growth lower bound from x to y is required. Positive
    Hessians at the endpoints alone cannot guarantee this hypothesis. -/
theorem refit_displacement {f g : E → ℝ} {x y : E} {μ δ τ : ℝ}
    (pos : 0 < μ) (growth : μ/2 * ‖y - x‖^2 ≤ f y - f x)
    (fit : g y ≤ g x + τ) (atx : |g x - f x| ≤ δ) (aty : |g y - f y| ≤ δ) :
    ‖y - x‖^2 ≤ (4*δ + 2*τ) / μ := by
  apply (le_div_iff₀ pos).mpr
  linarith [(abs_le.mp atx).2, (abs_le.mp aty).1]

end InverseBounds

#print axioms InverseBounds.combined
#print axioms InverseBounds.relative_combined
#print axioms InverseBounds.null_obstruction
#print axioms InverseBounds.same_null
#print axioms InverseBounds.target_se
#print axioms InverseBounds.gap_from_lower_model
#print axioms InverseBounds.minimum_drift
#print axioms InverseBounds.profile_drift
#print axioms InverseBounds.refit_displacement
