import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Necessary checks for screening a reversible pair or a surface balance.
    All bounds refer to the supplied samples and scalar contrasts. They give
    no control between samples or guarantee of a successful reduced fit. -/
namespace Discovery

section Samples

variable {ι : Type*} {samples : Finset ι} {w gross imbalance : ι → ℝ} {fraction : ℝ}

/-- Nonnegative quadrature weights preserve a common pointwise bound.
    For nonnegative forward and reverse rates the gross flow is their sum
    and the imbalance their difference. The undivided test includes zeros. -/
theorem integrated_imbalance
    (weights : ∀ i ∈ samples, 0 ≤ w i)
    (pointwise : ∀ i ∈ samples, |imbalance i| ≤ fraction * gross i) :
    ∑ i ∈ samples, w i * |imbalance i| ≤ fraction * ∑ i ∈ samples, w i * gross i := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i hi => ?_
  rw [mul_left_comm fraction]
  exact mul_le_mul_of_nonneg_left (pointwise i hi) (weights i hi)

/-- A zero total gross flow carries no evidence for a small relative error. -/
theorem integrated_fraction
    (weights : ∀ i ∈ samples, 0 ≤ w i)
    (pointwise : ∀ i ∈ samples, |imbalance i| ≤ fraction * gross i)
    (active : 0 < ∑ i ∈ samples, w i * gross i) :
    (∑ i ∈ samples, w i * |imbalance i|) / (∑ i ∈ samples, w i * gross i) ≤ fraction :=
  (div_le_iff₀ active).mpr (integrated_imbalance weights pointwise)

end Samples

/-- Two equally weighted samples with forward/reverse rates (1, 0) and
    (50, 50). The balanced high-flow sample masks the first in the integral. -/
theorem peak_counterexample :
    let g₁ : ℝ := 1 + 0
    let g₂ : ℝ := 50 + 50
    let d₁ : ℝ := 1 - 0
    let d₂ : ℝ := 50 - 50
    let ratio := (|d₁| + |d₂|) / (g₁ + g₂)
    0 < g₁ ∧ 0 < g₂ ∧ ratio = 1 / 101 ∧ ratio < 1 / 10 ∧
      max (|d₁| / g₁) (|d₂| / g₂) = 1 := by
  norm_num [max_def]

section Startup

variable {z v k h : ℝ}

/-- First backward Euler update from zero storage with input v and loss k*z.
    The relative imbalance depends only on the step times the decay rate. -/
theorem startup_fraction (stored : 0 < z) (feed : 0 < v) (decay : 0 ≤ k)
    (dt : 0 < h) (step : z = h * (v - k * z)) :
    |v - k * z| / (v + k * z) = 1 / (1 + 2 * k * h) := by
  have net : 0 < v - k * z := by
    have pos : 0 < h * (v - k * z) := step ▸ stored
    exact pos_of_mul_pos_right pos dt.le
  have gross := add_pos_of_pos_of_nonneg feed (mul_nonneg decay stored.le)
  have denom : 0 < 1 + 2 * k * h :=
    add_pos_of_pos_of_nonneg one_pos (mul_nonneg (mul_nonneg zero_le_two decay) dt.le)
  rw [abs_of_pos net, div_eq_div_iff gross.ne' denom.ne']
  calc
    _ = (v - k * z) + 2 * k * (h * (v - k * z)) := by ring
    _ = _ := by rw [← step]; ring

/-- Resolving the startup transient exposes a large relative storage term
    even when a longer first step has a small endpoint imbalance. -/
theorem startup_peak (stored : 0 < z) (feed : 0 < v) (decay : 0 ≤ k)
    (dt : 0 < h) (step : z = h * (v - k * z)) (fine : k * h ≤ 1 / 20) :
    10 / 11 ≤ |v - k * z| / (v + k * z) ∧ 1 / 10 < |v - k * z| / (v + k * z) := by
  rw [startup_fraction stored feed decay dt step]
  have denom : 0 < 1 + 2 * k * h := by linarith [mul_nonneg decay dt.le]
  have lower : 10 / 11 ≤ 1 / (1 + 2 * k * h) := by
    apply (le_div_iff₀ denom).mpr
    linarith
  exact ⟨lower, lt_of_lt_of_le (by norm_num) lower⟩

end Startup

/-- At a fixed speed, a is the change from the full prediction to the trial.
    The nuisance refit adds b in the same scalar observation or contrast. -/
theorem before_refit {a b budget cap : ℝ}
    (accepted : |a + b| ≤ budget) (bounded : |b| ≤ cap) :
    |a| ≤ budget + cap := by
  have h := abs_sub (a + b) b
  rw [add_sub_cancel_right] at h
  exact h.trans (add_le_add accepted bounded)

/-- Rejection is valid for every refit whose effect obeys the supplied cap. -/
theorem reject_refit {a budget cap : ℝ} (excess : budget + cap < |a|) :
    ∀ b : ℝ, |b| ≤ cap → budget < |a + b| := by
  intro b bounded
  exact lt_of_not_ge fun accepted => not_le_of_gt excess (before_refit accepted bounded)

/-- In the declared derivative map, cancellation in the fitted enthalpy
    direction leaves the common-speed derivative completely unrestricted. -/
theorem arbitrary_speed (s : ℝ) :
    ∃ A B C : ℝ, 2 * A - B = 0 ∧ C + A = s := by
  exact ⟨1, 2, s - 1, by ring, sub_add_cancel s 1⟩

theorem enthalpy_counterexample :
    ∃ A B C : ℝ, 2 * A - B = 0 ∧ C + A ≠ 0 := by
  obtain ⟨A, B, C, h, speed⟩ := arbitrary_speed 1
  exact ⟨A, B, C, h, speed.symm ▸ one_ne_zero⟩

end Discovery

#print axioms Discovery.integrated_imbalance
#print axioms Discovery.integrated_fraction
#print axioms Discovery.peak_counterexample
#print axioms Discovery.startup_fraction
#print axioms Discovery.startup_peak
#print axioms Discovery.before_refit
#print axioms Discovery.reject_refit
#print axioms Discovery.arbitrary_speed
#print axioms Discovery.enthalpy_counterexample
