module

public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import MemDyn.Core.Contrast
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

@[expose] public section

/-! # Interaction identification (Theorem 1, Appendices A.1–A.5) -/
open Matrix
namespace MemDyn

/-- At a stationary point neither stage can attenuate a sustained activity. -/
theorem unitGain {a z h u v : ℝ} (hu : 0 < u) (hv : 0 < v)
    (hz : u * (a - z) = 0) (hh : v * (z - h) = 0) : z = a ∧ h = a := by
  have az := sub_eq_zero.mp ((mul_eq_zero.mp hz).resolve_left hu.ne')
  have zh := sub_eq_zero.mp ((mul_eq_zero.mp hh).resolve_left hv.ne')
  exact ⟨az.symm, zh.symm.trans az.symm⟩

theorem fullKnockout (gain baseline y drive : ℝ) :
    (1 - 1) * (gain * y + drive) - 1 * gain * baseline = -gain * baseline := by ring

theorem decayCalibration {t initial δ : ℝ} (ht : 0 < t) (hi : initial ≠ 0) :
    -t⁻¹ * Real.log (Real.exp (-δ * t) * initial / initial) = δ := by
  rw [mul_div_cancel_right₀ _ hi, Real.log_exp]
  field_simp

/-- Theorem 1(i). The measured slope and plateau solve the rest and
equilibrium readout equations, respectively. -/
theorem singleClamp {R : Type} [Fintype R] (B : R → ℝ) {a D δ slope Y : ℝ}
    (ha : a ≠ 0) (hs : slope = a * D)
    (hy : δ * Y = a * D + ∑ r, a * B r) :
    D = slope / a ∧ D + ∑ r, B r = δ * Y / a ∧
      ∑ r, B r = δ * Y / a - D := by
  rw [← Finset.mul_sum, ← mul_add] at hy
  rw [hs, hy, mul_div_cancel_left₀ _ ha, mul_div_cancel_left₀ _ ha]
  exact ⟨rfl, rfl, by ring⟩

/-- Theorem 1(ii), allowing a shared nonzero intercept. -/
theorem pairClamp {a b δ wi wk g : ℝ} (Y : ℝ → ℝ → ℝ) (hab : a * b ≠ 0)
    (eq : ∀ x y, δ * (Y x y - Y 0 0) = x * wi + y * wk + x * y * g) :
    g = δ / (a * b) * (Y a b - Y a 0 - Y 0 b + Y 0 0) := by
  have he : (fun x y => δ * (Y x y - Y 0 0)) =
      production (fun x => x * wi) (fun y => y * wk) id id 0 g := by
    funext x y
    rw [eq]
    simp only [production, id_eq]
    ring
  have h := contrast_affine Y δ (Y 0 0) a 0 b 0
  rw [he, mixedProduction] at h
  simp only [id_eq, sub_zero, contrast] at h
  rw [div_mul_eq_mul_div, eq_div_iff hab, ← h]
  ring

section Feedback
variable {N S : Type} [Fintype N] [Fintype S]

/-- Signed first variations of the source equation and the equilibrium readout. -/
theorem feedbackSlopes (P : Matrix S N ℝ) (K U : Matrix N S ℝ) (C X : Matrix S S ℝ)
    (source : X = P * U - C) (readout : U = K * X) :
    U = K * (P * U - C) := by rw [← source, ← readout]

/-- Theorem 1(iii). Invertibility of the measured source changes is a
conclusion. No symmetry, acyclicity, or equality of the two dimensions. -/
theorem feedbackInversion [DecidableEq S] (P : Matrix S N ℝ) (K U : Matrix N S ℝ) (C : Matrix S S ℝ)
    (hC : IsUnit C.det) (hU : U = K * (P * U - C)) :
    IsUnit (P * U - C).det ∧ K = U * (P * U - C)⁻¹ := by
  have hx : (1 - P * K) * (P * U - C) = -C := by
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, ← hU]
    abel
  have hi : IsUnit (P * U - C).det := by
    apply isUnit_of_mul_isUnit_right (x := (1 - P * K).det)
    rw [← Matrix.det_mul, hx, Matrix.det_neg]
    exact (isUnit_one.neg.pow _).mul hC
  refine ⟨hi, ?_⟩
  calc
    K = K * (P * U - C) * (P * U - C)⁻¹ :=
      ((P * U - C).mul_nonsing_inv_cancel_right K hi).symm
    _ = _ := congrArg (· * (P * U - C)⁻¹) hU.symm

theorem totalResponse [DecidableEq N] (P : Matrix S N ℝ) (K U : Matrix N S ℝ) (C : Matrix S S ℝ)
    (h : IsUnit (1 - K * P).det) (hu : U = K * (P * U - C)) :
    U = (1 - K * P)⁻¹ * (-(K * C)) := by
  have e : (1 - K * P) * U = -(K * C) := by
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc]
    rw [Matrix.mul_sub] at hu
    exact sub_eq_iff_eq_add.mpr (by rw [neg_add_eq_sub]; exact hu)
  rw [← e, Matrix.nonsing_inv_mul_cancel_left _ _ h]

/-- Appendix A.5. Subtract the curvature due to the source signal first. -/
theorem hessianCorrection [DecidableEq S] (X H G sourceCurvature : Matrix S S ℝ)
    (hi : IsUnit X.det) (chain : H = Xᵀ * G * X + sourceCurvature) :
    Xᵀ⁻¹ * (H - sourceCurvature) * X⁻¹ = G := by
  have ht : IsUnit Xᵀ.det := by rwa [Matrix.det_transpose]
  rw [chain, add_sub_cancel_right, ← Matrix.mul_assoc,
    Matrix.nonsing_inv_mul_cancel_left _ _ ht, Matrix.mul_nonsing_inv_cancel_right _ _ hi]

omit [Fintype N] in
theorem finitePerturbations [DecidableEq S] {M : Type} [Fintype M]
    (Z : Matrix S M ℝ) (rightInv : Matrix M S ℝ) (W : Matrix N S ℝ)
    (Y : Matrix N M ℝ) (hZ : Z * rightInv = 1) (h : Y = W * Z) :
    Y * rightInv = W := by rw [h, Matrix.mul_assoc, hZ, Matrix.mul_one]

end Feedback

theorem signAndSupport {γ δ : ℝ} (hγ : 0 < γ) (hδ : 0 < δ) (w : ℝ) :
    (0 < γ * w / δ ↔ 0 < w) ∧ (γ * w / δ = 0 ↔ w = 0) := by
  simp [lt_div_iff₀ hδ, hδ.ne', hγ.ne', mul_pos_iff_of_pos_left hγ]

/-- Appendix A.1. A source-local LTC can change scale without changing its output. -/
theorem ltcScale (x f A a B d c : ℝ) (hc : 0 < c) :
    -(d + f) * (c * x) + f * (c * A) * a = c * (-(d + f) * x + f * A * a) ∧
    B / c * (c * x) = B * x := by
  exact ⟨by ring, by field_simp⟩

end MemDyn
