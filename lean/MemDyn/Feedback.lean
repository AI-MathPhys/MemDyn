module

public import MemDyn.Identification
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

@[expose] public section

/-! # Appendix A.5. Differentiation of the equilibrium equations

Each column of the observed response is the slope of a curve through
rest. Pair labels may be any finite type, with endpoints left and right.
-/
open Matrix
namespace MemDyn

private theorem activitySlope {x : ℝ → ℝ} {r : ℝ} (h : HasDerivAt x r 0)
    (h0 : x 0 = 0) (γ : ℝ) :
    HasDerivAt (fun t => Real.tanh (γ * x t)) (γ*r) 0 := by
  have hx := h.const_mul γ
  simp_rw [Real.tanh_eq_sinh_div_cosh]
  simpa [h0] using! (hx.sinh.div hx.cosh (by simp [h0]))

/-- Derive the signed matrix equation without assuming either first variation.
The input curves describe one knockdown at a time. -/
theorem branchSlopes {S N E : Type} [Fintype S] [Fintype N] [Fintype E]
    (P : Matrix S N ℝ) (C : Matrix S S ℝ) (U W : Matrix N S ℝ)
    (γ : S → ℝ) (δ : N → ℝ) (Γ : N → E → ℝ) (left right : E → S)
    (y : N → S → ℝ → ℝ) (x : S → S → ℝ → ℝ) (k : S → S → ℝ)
    (hy : ∀ j l, HasDerivAt (y j l) (U j l) 0)
    (rest : ∀ j l, y j l 0 = 0)
    (source : ∀ i l t, x i l t =
      (1 - k i l * t) * (∑ j, P i j * y j l t) - C i l * t)
    (readout : ∀ j l t, y j l t =
      ((∑ i, W j i * Real.tanh (γ i * x i l t)) +
       ∑ e, Γ j e * (Real.tanh (γ (left e) * x (left e) l t) *
         Real.tanh (γ (right e) * x (right e) l t))) / δ j) :
    U = (Matrix.of fun j i => W j i * γ i / δ j) * (P * U - C) := by
  have hx0 (i l : S) : x i l 0 = 0 := by rw [source]; simp [rest]
  have hx (i l : S) : HasDerivAt (x i l) ((P * U - C) i l) 0 := by
    have sum := HasDerivAt.fun_sum (u := Finset.univ)
      (fun j _ => (hy j l).const_mul (P i j))
    have h := ((((hasDerivAt_id' (0 : ℝ)).const_mul (k i l)).const_sub 1).mul sum).sub
      ((hasDerivAt_id' (0 : ℝ)).const_mul (C i l))
    rw [show x i l = _ from funext (source i l)]
    simpa [rest, Matrix.mul_apply] using! h
  have act (i l : S) := activitySlope (hx i l) (hx0 i l) (γ i)
  ext j l
  have h₁ := HasDerivAt.fun_sum (u := Finset.univ)
    (fun i _ => (act i l).const_mul (W j i))
  have h₂ := HasDerivAt.fun_sum (u := Finset.univ)
    (fun e _ => ((act (left e) l).mul (act (right e) l)).const_mul (Γ j e))
  have h := ((h₁.add h₂).div_const (δ j))
  have e := hy j l
  rw [show y j l = _ from funext (readout j l)] at e
  rw [e.unique h, Matrix.mul_apply]
  simp only [hx0, mul_zero, Real.tanh_zero, zero_mul, add_zero, Finset.sum_const_zero,
    div_eq_mul_inv, Finset.sum_mul, Matrix.of_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

end MemDyn
