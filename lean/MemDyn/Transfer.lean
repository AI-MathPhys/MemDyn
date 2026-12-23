module

public import MemDyn.Channels
public import MemDyn.Dynamics.Step
public import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals

@[expose] public section

/-! # From time-domain steps to production transfers

For distinct positive stage rates we solve the normalized step equations
and integrate the exact time record over the positive half-line.
-/
open Real Set MeasureTheory
noncomputable section
namespace MemDyn

def stepCurve (p q t : ℝ) : ℝ :=
  1 - (q/(q-p) * exp (-p*t) - p/(q-p) * exp (-q*t))

def constantStep {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (hd : p ≠ q) : Step where
  a := fun _ => p
  b := fun _ => q
  A := fun t => p*t
  B := fun t => q*t
  m := min p q
  pos := lt_min hp hq
  lowA := fun _ _ => min_le_left _ _
  lowB := fun _ _ => min_le_right _ _
  x := fun t => 1 - exp (-p*t)
  v := stepCurve p q
  x0 := by simp
  v0 := by
    have h := sub_ne_zero.mpr hd.symm
    simp only [stepCurve, mul_zero, exp_zero, mul_one, ← sub_div, div_self h, sub_self]
  dA := fun t _ => by simpa using (hasDerivAt_id' t).const_mul p
  dB := fun t _ => by simpa using (hasDerivAt_id' t).const_mul q
  dx := by
    intro t _
    convert (((hasDerivAt_id' t).const_mul (-p)).exp.const_sub 1) using 1
    ring
  dv := by
    intro t _
    have h := sub_ne_zero.mpr hd.symm
    have d (r : ℝ) := ((hasDerivAt_id' t).const_mul (-r)).exp
    unfold stepCurve
    convert (((d p).const_mul (q/(q-p))).sub ((d q).const_mul (p/(q-p)))).const_sub 1 using 1
    field_simp
    ring

theorem constantCurve (u : Step) {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (hd : p ≠ q)
    (ha : ∀ t, u.a t = p) (hb : ∀ t, u.b t = q) {t : ℝ} (ht : 0 ≤ t) :
    u.v t = stepCurve p q t :=
  u.complementary (constantStep hp hq hd) (funext ha) (funext hb) ht

private theorem weightedCurve (p q s t : ℝ) :
    exp (-s*t) * stepCurve p q t =
      exp (-s*t) - (q/(q-p)*exp (-(s+p)*t) - p/(q-p)*exp (-(s+q)*t)) := by
  rw [show -(s+p)*t = -s*t + -p*t by ring, show -(s+q)*t = -s*t + -q*t by ring,
    exp_add, exp_add]
  unfold stepCurve
  ring

theorem stepIntegral {p q s : ℝ} (hp : 0 < p) (hq : 0 < q) (hd : p ≠ q) (hs : 0 < s) :
    IntegrableOn (fun t => exp (-s*t) * stepCurve p q t) (Ioi 0) ∧
    (∫ t in Ioi (0 : ℝ), exp (-s*t) * stepCurve p q t) = transfer p q s / s := by
  have hi (x : ℝ) (hx : 0 < x) := integrableOn_exp_mul_Ioi (neg_lt_zero.mpr hx) 0
  have h₁ := (hi (s+p) (add_pos hs hp)).const_mul (q/(q-p))
  have h₂ := (hi (s+q) (add_pos hs hq)).const_mul (p/(q-p))
  simp_rw [weightedCurve]
  refine ⟨(hi s hs).sub (h₁.sub h₂), ?_⟩
  have hint : IntegrableOn (fun t => q/(q-p)*exp (-(s+p)*t) -
      p/(q-p)*exp (-(s+q)*t)) (Ioi 0) := h₁.sub h₂
  rw [integral_sub (hi s hs) hint, integral_sub h₁ h₂,
    integral_const_mul, integral_const_mul, integral_exp_mul_Ioi (by linarith),
    integral_exp_mul_Ioi (by linarith), integral_exp_mul_Ioi (by linarith)]
  have h := sub_ne_zero.mpr hd.symm
  simp only [mul_zero, exp_zero, transfer]
  field_simp
  ring

/-- The Laplace transform of the measured drive divided by the step
amplitude, multiplied by frequency. Apply separately to each target. -/
theorem bankTransfer {I : Type} [Fintype I] (p q B : I → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (hd : ∀ i, p i ≠ q i)
    {s α : ℝ} (hs : 0 < s) (hα : α ≠ 0) (D : ℝ) (drive : ℝ → ℝ)
    (obs : ∀ t, 0 < t → drive t = α * (D + ∑ i, B i * stepCurve (p i) (q i) t)) :
    s / α * (∫ t in Ioi (0 : ℝ), exp (-s*t) * drive t) =
      D + ∑ i, B i * transfer (p i) (q i) s := by
  let f := fun i t => B i * (exp (-s*t) * stepCurve (p i) (q i) t)
  have hi := fun i => stepIntegral (hp i) (hq i) (hd i) hs
  have hf (i : I) (_ : i ∈ Finset.univ) : IntegrableOn (f i) (Ioi 0) :=
    (hi i).1.const_mul _
  have eq : (∫ t in Ioi (0 : ℝ), exp (-s*t) * drive t) =
      ∫ t in Ioi (0 : ℝ), α * (D * exp (-s*t) + ∑ i, f i t) := by
    apply setIntegral_congr_fun measurableSet_Ioi
    intro t ht
    dsimp only
    rw [obs t ht, mul_left_comm, mul_add, Finset.mul_sum, mul_comm _ D]
    simp only [f, mul_left_comm (exp (-s*t))]
  rw [eq, integral_const_mul, integral_add
      ((integrableOn_exp_mul_Ioi (neg_lt_zero.mpr hs) 0).const_mul D)
      (integrable_finsetSum _ hf), integral_finsetSum _ hf,
      integral_const_mul, integral_exp_mul_Ioi (neg_lt_zero.mpr hs)]
  simp only [f, integral_const_mul, (hi _).2, mul_zero, exp_zero, neg_div_neg_eq]
  rw [← mul_assoc, div_mul_cancel₀ _ hα, mul_add, Finset.mul_sum]
  congr 1
  · field_simp
  · exact Finset.sum_congr rfl fun i _ => by field_simp

end MemDyn
