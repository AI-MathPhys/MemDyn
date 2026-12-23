module

public import Mathlib.Analysis.Calculus.Deriv.MeanValue

@[expose] public section

/-! # Finite averages over channels or experimental contrasts -/
namespace MemDyn

structure Weights (I : Type) [Fintype I] where
  w : I → ℝ
  nonneg : ∀ i, 0 ≤ w i
  total : ∑ i, w i = 1

namespace Weights
variable {I : Type} [Fintype I] (w : Weights I)

private theorem term_le {x y : ℝ} (i : I) (h : 0 < w.w i → x ≤ y) :
    w.w i * x ≤ w.w i * y := by
  rcases (w.nonneg i).eq_or_lt with hz | hp
  · simp [← hz]
  exact mul_le_mul_of_nonneg_left (h hp) hp.le

/-- Comparisons need only hold on the support of the weights. -/
theorem sum_le_sum {f g : I → ℝ} (h : ∀ i, 0 < w.w i → f i ≤ g i) :
    ∑ i, w.w i * f i ≤ ∑ i, w.w i * g i := by
  exact Finset.sum_le_sum fun i _ => w.term_le i (h i)

theorem sum_lt_sum {f g : I → ℝ} (h : ∀ i, 0 < w.w i → f i < g i) :
    ∑ i, w.w i * f i < ∑ i, w.w i * g i := by
  obtain ⟨i, _, hi⟩ := Finset.exists_ne_zero_of_sum_ne_zero
    (show (∑ i, w.w i) ≠ 0 by rw [w.total]; norm_num)
  have hp := lt_of_le_of_ne (w.nonneg i) (Ne.symm hi)
  refine Finset.sum_lt_sum ?_ ⟨i, Finset.mem_univ _, mul_lt_mul_of_pos_left (h i hp) hp⟩
  exact fun j _ => w.term_le j fun hj => (h j hj).le

theorem sum_const (c : ℝ) : ∑ i, w.w i * c = c := by
  rw [← Finset.sum_mul, w.total, one_mul]

end Weights
end MemDyn
