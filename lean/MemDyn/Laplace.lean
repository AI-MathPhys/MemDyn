module

public import Mathlib.Probability.Moments.ComplexMGF
public import Mathlib.Analysis.Analytic.IsolatedZeros
public import Mathlib.MeasureTheory.Function.L2Space
public import Mathlib.Analysis.InnerProductSpace.Projection.Submodule
public import Mathlib.MeasureTheory.Function.AEEqOfLIntegral
public import Mathlib.Tactic.Linarith

@[expose] public section

/-! # Uniqueness of a local Laplace transform

The analytic step in Proposition 1. We work with a finite measure tilted
at an interior rate, so the strip of convergence contains the imaginary axis.
-/
open Set Filter Topology MeasureTheory ProbabilityTheory
open scoped RealInnerProductSpace ENNReal
noncomputable section
namespace MemDyn.Kernels

theorem localMGF {μ ν : Measure ℝ} [IsFiniteMeasure μ] [IsFiniteMeasure ν]
    {a b : ℝ} (ha : a < 0) (hb : 0 < b)
    (hm : Ioo a b ⊆ integrableExpSet id μ) (hn : Ioo a b ⊆ integrableExpSet id ν)
    (he : EqOn (mgf id μ) (mgf id ν) (Ioo a b)) : μ = ν := by
  let U := {z : ℂ | z.re ∈ Ioo a b}
  have H : EqOn (complexMGF id μ) (complexMGF id ν) U := by
    have aux (ρ : Measure ℝ) (h : Ioo a b ⊆ integrableExpSet id ρ) :
        AnalyticOnNhd ℂ (complexMGF id ρ) U :=
      fun _ hz => analyticAt_complexMGF (interior_maximal h isOpen_Ioo hz)
    refine AnalyticOnNhd.eqOn_of_preconnected_of_frequently_eq (aux μ hm) (aux ν hn)
      ((convex_Ioo a b).linear_preimage Complex.reLm).isPreconnected
      (z₀ := ((0 : ℝ) : ℂ)) (show (0 : ℝ) ∈ Ioo a b from ⟨ha, hb⟩) ?_
    have hreal : ∃ᶠ x : ℝ in 𝓝[≠] 0, complexMGF id μ x = complexMGF id ν x := by
      apply Eventually.frequently
      filter_upwards [mem_nhdsWithin_of_mem_nhds (Ioo_mem_nhds ha hb)] with x hx
      rw [complexMGF_ofReal, complexMGF_ofReal, he hx]
    rw [frequently_iff_seq_forall] at hreal ⊢
    obtain ⟨xs, ht, heq⟩ := hreal
    refine ⟨fun n => (xs n : ℂ), ?_, heq⟩
    rw [tendsto_nhdsWithin_iff] at ht ⊢
    exact ⟨Complex.continuous_ofReal.continuousAt.tendsto.comp ht.1, by simpa using ht.2⟩
  apply Measure.ext_of_charFun
  funext t
  have h := H (show (t : ℂ) * Complex.I ∈ U by simp [U, ha, hb])
  rwa [complexMGF_id_mul_I, complexMGF_id_mul_I] at h

variable {μ : Measure ℝ} [IsFiniteMeasure μ]

/-- Two positive densities with the same local transform agree almost everywhere. -/
theorem tiltedUnique {a b : ℝ} (ha : a < 0) (hb : 0 < b) (f g : ℝ → ℝ)
    (hf : Integrable f μ) (hg : Integrable g μ)
    (pf : ∀ᵐ t ∂μ, 0 ≤ f t) (pg : ∀ᵐ t ∂μ, 0 ≤ g t)
    (if' : ∀ s ∈ Ioo a b, Integrable (fun t => f t * Real.exp (s*t)) μ)
    (ig' : ∀ s ∈ Ioo a b, Integrable (fun t => g t * Real.exp (s*t)) μ)
    (he : ∀ s ∈ Ioo a b, (∫ t, f t * Real.exp (s*t) ∂μ) =
      ∫ t, g t * Real.exp (s*t) ∂μ) : f =ᵐ[μ] g := by
  let m := fun (u : ℝ → ℝ) => μ.withDensity (fun t => ENNReal.ofReal (u t))
  have aux (u : ℝ → ℝ) (hu : Integrable u μ) (pu : ∀ᵐ t ∂μ, 0 ≤ u t)
      (iu : ∀ s ∈ Ioo a b, Integrable (fun t => u t * Real.exp (s*t)) μ) :
      Ioo a b ⊆ integrableExpSet id (m u) ∧
      ∀ s, mgf id (m u) s = ∫ t, u t * Real.exp (s*t) ∂μ := by
    have hm := hu.aemeasurable.ennreal_ofReal
    have ht : ∀ᵐ t ∂μ, ENNReal.ofReal (u t) < ∞ := Eventually.of_forall fun _ => ENNReal.ofReal_lt_top
    constructor
    · intro s hs
      apply (integrable_withDensity_iff_integrable_smul₀' hm ht).2
      refine (iu s hs).congr ?_
      filter_upwards [pu] with t h
      simp [ENNReal.toReal_ofReal h]
    · intro s
      unfold mgf m
      rw [integral_withDensity_eq_integral_toReal_smul₀ hm ht]
      apply integral_congr_ae
      filter_upwards [pu] with t h
      simp [ENNReal.toReal_ofReal h]
  obtain ⟨sf, ef⟩ := aux f hf pf if'
  obtain ⟨sg, eg⟩ := aux g hg pg ig'
  let : IsFiniteMeasure (m f) := isFiniteMeasure_withDensity_ofReal hf.hasFiniteIntegral
  let : IsFiniteMeasure (m g) := isFiniteMeasure_withDensity_ofReal hg.hasFiniteIntegral
  have hm : m f = m g := localMGF ha hb sf sg (by
    intro s hs
    rw [ef, eg, he s hs])
  have hd := (withDensity_eq_iff_of_sigmaFinite hf.aemeasurable.ennreal_ofReal
    hg.aemeasurable.ennreal_ofReal).mp hm
  filter_upwards [pf, pg, hd] with t h₁ h₂ h₃
  simpa [ENNReal.toReal_ofReal h₁, ENNReal.toReal_ofReal h₂] using congrArg ENNReal.toReal h₃


/-- If a closed subspace contains all local exponentials, its orthogonal
complement vanishes. We compare the densities |g|+g and |g|. -/
theorem expComplete {a b : ℝ} (ha : a < 0) (hb : 0 < b)
    (V : Submodule ℝ (Lp ℝ 2 μ)) (hV : IsClosed (V : Set (Lp ℝ 2 μ)))
    (h : ∀ s ∈ Ioo a b, ∃ v ∈ V, v =ᵐ[μ] fun t => Real.exp (s*t)) : V = ⊤ := by
  let : CompleteSpace V := hV.completeSpace_coe
  apply Submodule.orthogonal_eq_bot_iff.mp
  apply (Submodule.eq_bot_iff _).mpr
  intro g hg
  have mem := Lp.memLp g
  have hi := mem.integrable (by norm_num)
  have aux (s : ℝ) (hs : s ∈ Ioo a b) :
      Integrable (fun t => |g t| * Real.exp (s*t)) μ ∧
      Integrable (fun t => g t * Real.exp (s*t)) μ ∧
      (∫ t, g t * Real.exp (s*t) ∂μ) = 0 := by
    obtain ⟨v, hv, hv'⟩ := h s hs
    have he : (fun t => ⟪v t, g t⟫) =ᵐ[μ] fun t => g t * Real.exp (s*t) := by
      filter_upwards [hv'] with t ht
      simp [ht, RCLike.inner_apply, mul_comm]
    have hint := (L2.integrable_inner (𝕜 := ℝ) v g).congr he
    refine ⟨?_, hint, ?_⟩
    · simpa [abs_mul, abs_of_pos (Real.exp_pos _)] using hint.abs
    · rw [← integral_congr_ae he, ← L2.inner_def]
      exact hg v hv
  have hzero : (fun t => |g t| + g t) =ᵐ[μ] fun t => |g t| := by
    apply tiltedUnique ha hb (fun t => |g t| + g t) (fun t => |g t|) (hi.abs.add hi) hi.abs
      (.of_forall fun t => by linarith [neg_le_abs (g t)])
      (.of_forall fun t => abs_nonneg _)
    · intro s hs
      simpa [add_mul] using! (aux s hs).1.add (aux s hs).2.1
    · exact fun s hs => (aux s hs).1
    · intro s hs
      simp only [add_mul, integral_add (aux s hs).1 (aux s hs).2.1, (aux s hs).2.2, add_zero]
  apply Lp.ext
  filter_upwards [hzero, Lp.coeFn_zero ℝ 2 μ] with t ht ht'
  rw [ht']
  simpa using ht

end MemDyn.Kernels
