module

public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.Positivity
public import Mathlib.Analysis.Calculus.Deriv.MeanValue

@[expose] public section

/-! # Appendix A.2. Collinear inputs and low-rank interactions -/
open Filter Topology
namespace MemDyn

/-- Solve the two population normal equations with variance v and
inputs a₂ = ρ a₁. As μ tends to zero, the second coefficient need not vanish. -/
theorem collinearRidge {v μ : ℝ} (hv : 0 < v) (hm : 0 < μ) (ρ w x y : ℝ)
    (h₁ : (v+μ)*x + ρ*v*y = v*w)
    (h₂ : ρ*v*x + (ρ^2*v+μ)*y = ρ*v*w) :
    x = v*w / (v*(1+ρ^2)+μ) ∧ y = ρ*x := by
  have he : μ * (y - ρ*x) = 0 := by linear_combination h₂ - ρ*h₁
  have hy := sub_eq_zero.mp ((mul_eq_zero.mp he).resolve_left hm.ne')
  refine ⟨(eq_div_iff (by positivity)).mpr ?_, hy⟩
  rw [hy] at h₁
  linear_combination h₁

theorem collinearLimit {v : ℝ} (hv : 0 < v) (ρ w : ℝ) :
    Tendsto (fun μ : ℝ => (v*w / (v*(1+ρ^2)+μ), ρ*(v*w / (v*(1+ρ^2)+μ))))
      (𝓝[>] 0) (𝓝 (w / (1+ρ^2), ρ*w / (1+ρ^2))) := by
  have h : Tendsto (fun μ : ℝ => v*w / (v*(1+ρ^2)+μ))
      (𝓝[>] 0) (𝓝 (w / (1+ρ^2))) := by
    have ht : Tendsto (fun μ : ℝ => μ) (𝓝[>] 0) (𝓝 0) :=
      tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
    have eq : v*w / (v*(1+ρ^2)+0) = w / (1+ρ^2) := by
      rw [add_zero, mul_div_mul_left _ _ hv.ne']
    rw [← eq]
    exact (tendsto_const_nhds (x := v*w)).div (ht.const_add (v*(1+ρ^2)))
      (show v*(1+ρ^2)+0 ≠ 0 by positivity)
  simpa [mul_div_assoc] using h.prodMk_nhds (h.const_mul ρ)

/-- Removing the diagonal gives exactly the ordered off-diagonal terms.
The two orientations of each pair give the symmetric coefficient below. -/
theorem hollowProduct {S : Type} [Fintype S] [DecidableEq S] (M Q h : S → ℝ) :
    (∑ i, M i * h i) * (∑ k, Q k * h k) - (∑ i, M i * Q i * h i^2) =
      ∑ i, ∑ k ∈ Finset.univ.erase i, M i * Q k * h i * h k := by
  rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum, ← Finset.sum_erase_add _ _ (Finset.mem_univ i)]
  have hdiag : M i * h i * (Q i * h i) = M i * Q i * h i^2 := by ring
  rw [hdiag, add_sub_cancel_right]
  exact Finset.sum_congr rfl fun k _ => by ring

theorem symmetricPair (a b c d x y : ℝ) :
    a*d*x*y + b*c*y*x = (a*d + b*c)*x*y := by ring

end MemDyn
