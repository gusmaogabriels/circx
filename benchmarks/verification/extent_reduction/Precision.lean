import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Precision

/-- Each contrast is measured relative to the same full center. The envelope
must cover both. An additional independent bias must be charged separately. -/
theorem transfer {truth full reduced W S N : ℝ}
    (covered : |full - truth| ≤ S + N)
    (shift : |reduced - full| ≤ W - S - N) :
    |reduced - truth| ≤ W := by
  linarith [abs_sub_le reduced full truth]

theorem both {truth full common refit W S N : ℝ}
    (covered : |full - truth| ≤ S + N)
    (budget : max |common - full| |refit - full| ≤ W - S - N) :
    |common - truth| ≤ W ∧ |refit - truth| ≤ W :=
  ⟨transfer covered ((le_max_left _ _).trans budget),
   transfer covered ((le_max_right _ _).trans budget)⟩

/-- The event on the reference must hold simultaneously over the protected
targets. This implication needs no independence among the targets. -/
theorem simultaneous {I : Type*} {truth full common refit W S N : I → ℝ}
    (covered : ∀ i, |full i - truth i| ≤ S i + N i)
    (budget : ∀ i, max |common i - full i| |refit i - full i| ≤ W i - S i - N i) :
    ∀ i, |common i - truth i| ≤ W i ∧ |refit i - truth i| ≤ W i :=
  fun i => both (covered i) (budget i)

theorem normalized {D W S N : ℝ} (positive : 0 < W - S - N) :
    D / (W - S - N) ≤ 1 ↔ D ≤ W - S - N := by
  rw [div_le_iff₀ positive, one_mul]

theorem units {D W S N c : ℝ} (pos : 0 < c) (room : 0 < W - S - N) :
    c * D / (c * W - c * S - c * N) = D / (W - S - N) := by
  have h : c * W - c * S - c * N = c * (W - S - N) := by ring
  rw [h, div_eq_div_iff (mul_pos pos room).ne' room.ne']
  ring

/-- H includes any independently bounded change of the target derivative.
The protected standard error obeys a relative factor bound as in target_se. -/
theorem factor_budget {W N D H R ε : ℝ}
    (room : 0 < W - N - D) (small : ε < 1)
    (width : R ≤ H / (1-ε)) (allowed : ε ≤ 1 - H / (W-N-D)) :
    R + N + D ≤ W := by
  have h : H / (W-N-D) ≤ 1-ε := by linarith
  have upper := (div_le_iff₀ room).mp h
  have bound : H / (1-ε) ≤ W-N-D := by
    rw [div_le_iff₀ (sub_pos.mpr small), mul_comm]
    exact upper
  linarith

/-- A hard stop on zero headroom also blocks a coincident pair. -/
theorem no_room {W S N : ℝ} (spent : W ≤ S + N) : ¬ 0 < W - S - N := by
  linarith
end Precision
#print axioms Precision.transfer
#print axioms Precision.both
#print axioms Precision.simultaneous
#print axioms Precision.normalized
#print axioms Precision.units
#print axioms Precision.factor_budget
#print axioms Precision.no_room
