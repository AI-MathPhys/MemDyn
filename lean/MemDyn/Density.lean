module

public import MemDyn.Laplace
public import Mathlib.MeasureTheory.Function.Holder
public import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Ring

@[expose] public section

/-! # Proposition 1. Density of equal-rate impulse responses

Tilt Lebesgue measure by t exp(-p t) at an interior rate p. Exponentials
near frequency zero are total in the resulting L² by the local transform
argument. Transfer the result to L¹ and undo the tilt.
-/
open Set Filter MeasureTheory Real
open scoped NNReal ENNReal
noncomputable section
namespace MemDyn.Kernels

theorem expCompleteOne {μ : Measure ℝ} [IsFiniteMeasure μ]
    {a b : ℝ} (ha : a < 0) (hb : 0 < b)
    (V : Submodule ℝ (Lp ℝ 1 μ)) (hV : IsClosed (V : Set (Lp ℝ 1 μ)))
    (h : ∀ s ∈ Ioo a b, MemLp (fun t => exp (s*t)) 2 μ ∧
      ∃ v ∈ V, v =ᵐ[μ] fun t => exp (s*t)) : V = ⊤ := by
  let one : Lp ℝ 2 μ := (memLp_const (μ := μ) (p := 2) (1 : ℝ)).toLp _
  let T := (ContinuousLinearMap.mul ℝ ℝ).holderL μ 2 2 1 one
  have coe (v : Lp ℝ 2 μ) : T v =ᵐ[μ] v := by
    have h1 : one =ᵐ[μ] fun _ => (1 : ℝ) := MemLp.coeFn_toLp _
    filter_upwards [ContinuousLinearMap.coeFn_holder (r := 1) (ContinuousLinearMap.mul ℝ ℝ)
      one v, h1] with x hx ho
    simpa [T, ho, ContinuousLinearMap.holderL, ContinuousLinearMap.holderₗ] using hx
  have H : V.comap T.toLinearMap = ⊤ := by
    apply expComplete ha hb _ (hV.preimage T.continuous)
    intro s hs
    obtain ⟨hm, v, hv, hv'⟩ := h s hs
    refine ⟨hm.toLp _, ?_, hm.coeFn_toLp⟩
    have eq : T (hm.toLp _) = v := Lp.ext (((coe _).trans hm.coeFn_toLp).trans hv'.symm)
    change T _ ∈ V
    rwa [eq]
  apply eq_top_iff.mpr
  intro u _
  refine Lp.induction ENNReal.one_ne_top (fun w : Lp ℝ 1 μ => w ∈ V) ?_ ?_ hV u
  · intro c s hs hμs
    let v := indicatorConstLp 2 hs hμs.ne c
    have hv : v ∈ V.comap T.toLinearMap := by rw [H]; trivial
    have he : T v = indicatorConstLp 1 hs hμs.ne c :=
      Lp.ext (((coe v).trans indicatorConstLp_coeFn).trans indicatorConstLp_coeFn.symm)
    rw [Lp.simpleFunc.coe_indicatorConst, ← he]
    exact hv
  · exact fun _ _ _ _ _ h₁ h₂ => V.add_mem h₁ h₂

abbrev time : Measure ℝ := volume.restrict (Ioi 0)
def weight (p t : ℝ) : ℝ≥0 := (t * exp (-p*t)).toNNReal
def impulse (p t : ℝ) : ℝ := p^2 * t * exp (-p*t)

theorem integrableWeight {p : ℝ} (hp : 0 < p) :
    Integrable (fun t => t * exp (-p*t)) time := by
  simpa [Real.rpow_one, IntegrableOn, time] using
    integrableOn_rpow_mul_exp_neg_mul_rpow (s := 1) (by norm_num) (p := 1) one_pos hp

theorem integrableImpulse {p : ℝ} (hp : 0 < p) : Integrable (impulse p) time := by
  unfold impulse
  simpa [mul_assoc] using (integrableWeight hp).const_mul (p^2)

theorem coeWeight (p : ℝ) : ∀ᵐ t ∂time, (weight p t : ℝ) = t * exp (-p*t) ∧
    (weight p t : ℝ) ≠ 0 := by
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
  have h := mul_pos (show 0 < t from ht) (exp_pos (-p*t))
  unfold weight
  rw [Real.coe_toNNReal _ h.le]
  exact ⟨rfl, h.ne'⟩

def family (I : Set ℝ) : Set (Lp ℝ 1 time) :=
  {k | ∃ p ∈ I, k =ᵐ[time] impulse p}

/-- Closure of the finite real span in L¹ of the positive half-line. -/
theorem kernelDensity {I : Set ℝ} (ho : IsOpen I) (hn : I.Nonempty)
    (hp : I ⊆ Ioi 0) : (Submodule.span ℝ (family I)).topologicalClosure = ⊤ := by
  obtain ⟨p, hpi⟩ := hn
  have pos : 0 < p := hp hpi
  obtain ⟨a, b, hab, sub⟩ := mem_nhds_iff_exists_Ioo_subset.mp (ho.mem_nhds hpi)
  let μ := time.withDensity fun t => (weight p t : ℝ≥0∞)
  have hw : Measurable (weight p) := by unfold weight; fun_prop
  have hμ : IsFiniteMeasure μ :=
    isFiniteMeasure_withDensity_ofReal (integrableWeight pos).hasFiniteIntegral
  let T := withDensitySMulLI (E := ℝ) time hw
  have coe (u : Lp ℝ 1 μ) : T u =ᵐ[time] fun t => (weight p t : ℝ) * u t :=
    (memL1_smul_of_L1_withDensity hw u).coeFn_toLp
  have transfer {f g : ℝ → ℝ} (h : f =ᵐ[μ] g) : f =ᵐ[time] g := by
    filter_upwards [(ae_withDensity_iff hw.coe_nnreal_ennreal).mp h, coeWeight p]
      with t ht hh
    exact ht (ENNReal.coe_ne_zero.mpr (fun he => hh.2 (by rw [he]; rfl)))
  let V := (Submodule.span ℝ (family I)).topologicalClosure
  have full : V.comap T.toLinearMap = ⊤ := by
    apply expCompleteOne (μ := μ) (a := p-b) (b := min (p-a) (p/2))
      (sub_neg.mpr hab.2) (lt_min (sub_pos.mpr hab.1) (half_pos pos)) _
      ((Submodule.isClosed_topologicalClosure _).preimage T.continuous)
    intro s hs
    obtain ⟨hs₁, hs₂⟩ := lt_min_iff.mp hs.2
    have hi : p-s ∈ I := sub ⟨by linarith, by linarith [hs.1]⟩
    have hq : 0 < p-s := hp hi
    have mem : MemLp (fun t => exp (s*t)) 2 μ := by
      apply (memLp_two_iff_integrable_sq (by fun_prop)).mpr
      apply (integrable_withDensity_iff_integrable_smul hw).mpr
      apply (integrableWeight (show 0 < p-2*s by linarith)).congr
      filter_upwards [coeWeight p] with t ht
      rw [NNReal.smul_def, smul_eq_mul, ht.1, mul_assoc, sq, ← exp_add, ← exp_add]
      congr 2
      ring
    have m := mem.mono_exponent (show (1 : ℝ≥0∞) ≤ 2 by norm_num)
    let v := m.toLp _
    refine ⟨mem, v, ?_, m.coeFn_toLp⟩
    have hk : (p-s)^2 • T v ∈ family I := by
      refine ⟨p-s, hi, ?_⟩
      filter_upwards [Lp.coeFn_smul ((p-s)^2) (T v), coe v, transfer m.coeFn_toLp,
        coeWeight p] with t h₁ h₂ h₃ h₄
      rw [h₁, Pi.smul_apply, smul_eq_mul, h₂, h₄.1, show v t = _ from h₃,
        mul_assoc t, ← exp_add, show -p*t + s*t = -(p-s)*t by ring]
      unfold impulse
      ring
    have hmem : (p-s)^2 • T v ∈ V :=
      Submodule.le_topologicalClosure _ (Submodule.subset_span hk)
    have hne := pow_ne_zero 2 hq.ne'
    change T v ∈ V
    have cancel : ((p-s)^2)⁻¹ • ((p-s)^2 • T v) = T v := by
      rw [smul_smul, inv_mul_cancel₀ hne, one_smul]
    exact cancel ▸ V.smul_mem ((p-s)^2)⁻¹ hmem
  apply eq_top_iff.mpr
  intro f _
  let g := fun t => f t / (weight p t : ℝ)
  have hmul : (fun t => weight p t • g t) =ᵐ[time] f := by
    filter_upwards [coeWeight p] with t ht
    rw [NNReal.smul_def, smul_eq_mul, mul_div_cancel₀ _ ht.2]
  have mg : MemLp g 1 μ := memLp_one_iff_integrable.mpr
    ((integrable_withDensity_iff_integrable_smul hw).mpr
      ((memLp_one_iff_integrable.mp (Lp.memLp f)).congr hmul.symm))
  have he : T (mg.toLp _) = f := by
    apply Lp.ext
    filter_upwards [coe (mg.toLp _), transfer mg.coeFn_toLp, hmul] with t ht he hh
    rw [ht, he]
    exact hh
  rw [← he]
  change mg.toLp _ ∈ V.comap T.toLinearMap
  rw [full]
  trivial

end MemDyn.Kernels
