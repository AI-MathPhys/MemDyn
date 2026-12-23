module

public import MemDyn.Core.Contrast
public import MemDyn.Dynamics.Comparison
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import MemDyn.Core.Loss

@[expose] public section

/-! # Mixed production, memory interventions and orthogonal corrections -/
open Matrix MeasureTheory
open scoped RealInnerProductSpace
namespace MemDyn

section Pair
variable {A B : Type} (f : A → ℝ) (g : B → ℝ) (u : A → ℝ) (v : B → ℝ)
    (c γ : ℝ)

/-- Proposition 1, rank assertion, with arbitrary common baseline histories. -/
theorem mixedRank {M N : Type} [Fintype N] [DecidableEq N]
    (x : M → A) (y : N → B) (x₀ : A) (y₀ : B) :
    (Matrix.of fun i j =>
      contrast (production f g u v c γ) (x i) x₀ (y j) y₀).rank ≤ 1 := by
  simp_rw [mixedProduction]
  exact Matrix.rank_vecMulVec_le (fun i => γ * (u (x i) - u x₀)) (fun j => v (y j) - v y₀)

/-- Corollary 1. The same measurement works for either direction of the step. -/
theorem partnerClamp (x x₀ plateau : A) (y y₀ : B)
    (hu : u x₀ = 0) (hv : v y₀ = 0)
    (hne : contrast (production f g u v c γ) plateau x₀ y y₀ ≠ 0) :
    contrast (production f g u v c γ) x x₀ y y₀ /
      contrast (production f g u v c γ) plateau x₀ y y₀ = u x / u plateau := by
  simp only [mixedProduction, hu, hv, sub_zero] at *
  obtain ⟨h, hy⟩ := mul_ne_zero_iff.mp hne
  obtain ⟨hg, hp⟩ := mul_ne_zero_iff.mp h
  field_simp

theorem minorZero (a b c d : ℝ) : a*c*(b*d) - a*d*(b*c) = 0 := by ring

theorem twoWindowsImpossible (r : ℝ) (hr : r ≠ 0) (a b c d : ℝ)
    (h₁ : a*c = r) (h₂ : a*d = 0) (h₃ : b*c = 0) (h₄ : b*d = r) : False := by
  have h := minorZero a b c d
  rw [h₁, h₂, h₃, h₄, zero_mul, sub_zero] at h
  exact mul_ne_zero hr hr h
end Pair

theorem imperfectReset {E : Type*} [NormedAddCommGroup E] (a b x y : E)
    (err : ℝ) (h : ‖x - y‖ ≤ err) :
    ‖a - b‖ ≤ 2 * max ‖x - a‖ ‖y - b‖ + err := by
  have h₁ := norm_sub_le_norm_sub_add_norm_sub a x b
  rw [norm_sub_rev a x] at h₁
  linarith [norm_sub_le_norm_sub_add_norm_sub x y b,
    le_max_left ‖x - a‖ ‖y - b‖, le_max_right ‖x - a‖ ‖y - b‖]

/-- Proposition 3. The common-forecast bound specializes to Hilbert L² errors. -/
theorem resetLowerBound {E : Type*} [NormedAddCommGroup E] (y₁ y₂ forecast : E) :
    ‖y₁ - y₂‖ / 2 ≤ max ‖forecast - y₁‖ ‖forecast - y₂‖ := by
  have h := imperfectReset y₁ y₂ forecast forecast 0 (by simp)
  linarith

/-- Variation of constants derived directly from both target ODEs.
The common direct drive cancels before integration. -/
theorem splice (a b δ : ℝ) (y z direct p q : ℝ → ℝ)
    (hy : ∀ s ∈ Set.uIcc a b, HasDerivAt y (direct s + p s - δ * y s) s)
    (hz : ∀ s ∈ Set.uIcc a b, HasDerivAt z (direct s + q s - δ * z s) s)
    (hi : IntervalIntegrable (fun s => Real.exp (-δ * (b - s)) * (p s - q s)) volume a b) :
    y b - z b = Real.exp (-δ * (b - a)) * (y a - z a) +
      ∫ s in a..b, Real.exp (-δ * (b - s)) * (p s - q s) := by
  let F := fun s => Real.exp (-δ * (b - s)) * (y s - z s)
  have h : ∀ s ∈ Set.uIcc a b, HasDerivAt F (Real.exp (-δ * (b - s)) * (p s - q s)) s := by
    intro s hs
    have de : HasDerivAt (fun t => -δ * (b - t)) δ s := by
      simpa using (((hasDerivAt_id' s).const_sub b).const_mul (-δ))
    convert integratingFactor de ((hy s hs).fun_sub (hz s hs)) using 1
    ring
  have e := intervalIntegral.integral_eq_sub_of_hasDerivAt h hi
  rw [e]
  simp [F]

section Orthogonal
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem mseGain (R Q : E) (m : ℝ) :
    (‖R‖ ^ 2 - ‖R - Q‖ ^ 2) / m = (2 * ⟪R, Q⟫ - ‖Q‖ ^ 2) / m := by
  rw [lossReduction]

theorem improvesIff (R Q : E) {m : ℝ} (hm : 0 < m) :
    ‖R - Q‖ ^ 2 / m < ‖R‖ ^ 2 / m ↔ ‖Q‖ ^ 2 < 2 * ⟪R, Q⟫ := by
  rw [div_lt_div_iff_of_pos_right hm, lossImproves]

theorem ridgeLeakage (o q : E) {η : ℝ} (hη : 0 < η) :
    let c := ⟪o, q⟫ / (‖o‖ ^ 2 + η)
    ⟪o, q - c • o⟫ = η * c := by
  dsimp
  rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
  have h : 0 < ‖o‖ ^ 2 + η := by positivity
  field_simp
  ring

/-- The joint objective splits, including separate arbitrary penalties. -/
theorem ridgeSplit (Y X Z : E) (hxz : ⟪X, Z⟫ = 0) (μ ν : ℝ) :
    ‖Y - X - Z‖ ^ 2 + μ + ν =
      (‖Y - X‖ ^ 2 + μ) + (‖Z‖ ^ 2 - 2 * ⟪Y, Z⟫ + ν) := by
  have gain := lossReduction (Y - X) Z
  rw [inner_sub_left, hxz] at gain
  linarith

/-- Proposition 5. Equality of observed minimizer sets at a fixed latent
coefficient, including zero penalty. Uniqueness is not required. -/
theorem preservesObserved {W : Type*} (X : W → E) (Y Z : E) (penalty : W → ℝ)
    (ν : ℝ) (orth : ∀ w, ⟪X w, Z⟫ = 0) (w : W) :
    (∀ v, ‖Y - X w - Z‖ ^ 2 + penalty w + ν ≤ ‖Y - X v - Z‖ ^ 2 + penalty v + ν) ↔
      ∀ v, ‖Y - X w‖ ^ 2 + penalty w ≤ ‖Y - X v‖ ^ 2 + penalty v := by
  simp only [ridgeSplit Y _ Z (orth _) _ ν, add_le_add_iff_right]

end Orthogonal

/-- Projection identities Pᵀ=P and P X=X suffice, even for a deficient design. -/
theorem projectedFeatures {n p q : Type} [Fintype n] [DecidableEq n]
    (P : Matrix n n ℝ) (X : Matrix n p ℝ) (Z : Matrix n q ℝ)
    (hs : Pᵀ = P) (hx : P * X = X) : Xᵀ * ((1 - P) * Z) = 0 := by
  have h := congrArg Matrix.transpose hx
  rw [Matrix.transpose_mul, hs] at h
  rw [← Matrix.mul_assoc, Matrix.mul_sub, Matrix.mul_one, h, sub_self, Matrix.zero_mul]

end MemDyn
