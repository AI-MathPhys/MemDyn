module

public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.Positivity

@[expose] public section

/-! # Scalar differential inequalities

All comparisons use the same integrating factor. The pointwise derivative
identity also applies to the reset integral on intervals away from zero.
-/
open Set Real
namespace MemDyn

theorem integratingFactor {A f : ℝ → ℝ} {a d t : ℝ}
    (ha : HasDerivAt A a t) (hf : HasDerivAt f d t) :
    HasDerivAt (fun s => exp (A s) * f s) (exp (A t) * (d + a * f t)) t := by
  convert ha.exp.mul hf using 1
  ring

/-- Retain the initial value so that a strict initial gap stays strict. -/
theorem weightedComparison {f d A a : ℝ → ℝ} {T : ℝ} (hT : 0 ≤ T)
    (hf : ∀ t, 0 ≤ t → HasDerivAt f (d t) t)
    (ha : ∀ t, 0 ≤ t → HasDerivAt A (a t) t)
    (hs : ∀ t ∈ Icc 0 T, 0 ≤ d t + a t * f t) :
    exp (A 0) * f 0 ≤ exp (A T) * f T := by
  have dg := fun t ht => integratingFactor (ha t ht) (hf t ht)
  have mono : MonotoneOn (fun t => exp (A t) * f t) (Icc 0 T) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun t ht => (dg t ht.1).continuousAt.continuousWithinAt)
      (fun t ht => (dg t (interior_subset ht).1).differentiableAt.differentiableWithinAt) ?_
    intro t ht
    rw [(dg t (interior_subset ht).1).deriv]
    exact mul_nonneg (Real.exp_pos _).le (hs t (interior_subset ht))
  exact mono (left_mem_Icc.mpr hT) (right_mem_Icc.mpr hT) hT

/-- Positive integrating factor comparison on a finite interval. -/
theorem comparison {f d A a : ℝ → ℝ} {T : ℝ} (hT : 0 ≤ T)
    (h0 : 0 ≤ f 0) (hf : ∀ t, 0 ≤ t → HasDerivAt f (d t) t)
    (ha : ∀ t, 0 ≤ t → HasDerivAt A (a t) t)
    (hs : ∀ t ∈ Icc 0 T, 0 ≤ d t + a t * f t) : 0 ≤ f T := by
  exact nonneg_of_mul_nonneg_right
    ((mul_nonneg (exp_pos _).le h0).trans (weightedComparison hT hf ha hs)) (exp_pos _)

/-- A single supersolution bounds both signs of x. The input is the
residual x' + a x, allowing time-dependent rates and arbitrary drives. -/
theorem absBarrier {x dx b db A a : ℝ → ℝ} {T : ℝ} (hT : 0 ≤ T)
    (h0 : |x 0| ≤ b 0)
    (hx : ∀ t, 0 ≤ t → HasDerivAt x (dx t) t)
    (hb : ∀ t, 0 ≤ t → HasDerivAt b (db t) t)
    (ha : ∀ t, 0 ≤ t → HasDerivAt A (a t) t)
    (hs : ∀ t ∈ Icc 0 T, |dx t + a t * x t| ≤ db t + a t * b t) :
    |x T| ≤ b T := by
  obtain ⟨lo, hi⟩ := abs_le.mp h0
  apply abs_le.mpr
  constructor
  · rw [neg_le_iff_add_nonneg, add_comm]
    refine comparison (f := fun t => b t + x t) (d := fun t => db t + dx t)
      hT (by linarith) (fun t ht => (hb t ht).add (hx t ht)) ha ?_
    intro t ht
    linarith [(abs_le.mp (hs t ht)).1]
  · apply sub_nonneg.mp
    refine comparison (f := fun t => b t - x t) (d := fun t => db t - dx t)
      hT (sub_nonneg.mpr hi) (fun t ht => (hb t ht).sub (hx t ht)) ha ?_
    intro t ht
    linarith [(abs_le.mp (hs t ht)).2]

/-- Order for a single relaxation stage. The slower signal must still
be below its input. Apply once per stage of a cascade. -/
theorem relaxationOrder {x y u v a b A : ℝ → ℝ} {T : ℝ}
    (hT : 0 ≤ T) (h0 : y 0 ≤ x 0)
    (hx : ∀ t, 0 ≤ t → HasDerivAt x (a t * (u t - x t)) t)
    (hy : ∀ t, 0 ≤ t → HasDerivAt y (b t * (v t - y t)) t)
    (dA : ∀ t, 0 ≤ t → HasDerivAt A (a t) t)
    (pos : ∀ t ∈ Icc 0 T, 0 ≤ a t)
    (rates : ∀ t ∈ Icc 0 T, b t ≤ a t)
    (inputs : ∀ t ∈ Icc 0 T, v t ≤ u t)
    (lag : ∀ t ∈ Icc 0 T, y t ≤ v t) : y T ≤ x T := by
  apply sub_nonneg.mp
  refine comparison (f := fun t => x t - y t) hT (sub_nonneg.mpr h0)
    (fun t ht => (hx t ht).sub (hy t ht)) dA ?_
  intro t ht
  linarith [mul_nonneg (sub_nonneg.mpr (rates t ht)) (sub_nonneg.mpr (lag t ht)),
    mul_nonneg (pos t ht) (sub_nonneg.mpr (inputs t ht))]

end MemDyn
