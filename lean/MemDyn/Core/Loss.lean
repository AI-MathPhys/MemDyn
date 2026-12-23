module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

@[expose] public section

/-! # Squared prediction errors in a real inner product space -/
open scoped RealInnerProductSpace
namespace MemDyn
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Reduction in squared loss after applying a correction to a residual. -/
theorem lossReduction (R Q : E) :
    ‖R‖ ^ 2 - ‖R - Q‖ ^ 2 = 2 * ⟪R, Q⟫ - ‖Q‖ ^ 2 := by
  rw [norm_sub_sq_real]
  ring

theorem lossImproves (R Q : E) :
    ‖R - Q‖ ^ 2 < ‖R‖ ^ 2 ↔ ‖Q‖ ^ 2 < 2 * ⟪R, Q⟫ := by
  rw [← sub_pos, lossReduction, sub_pos]

end MemDyn
