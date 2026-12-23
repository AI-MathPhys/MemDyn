module

public import Mathlib.Probability.Distributions.Gaussian.Real
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
public import MemDyn.Core.Loss

@[expose] public section

/-! # Pulse exchange (Theorem 2, Appendix H.2)

In the orthogonal contrast coordinates the observation under the first
assignment is (a-X,b-Y) for independent standard normals X,Y. The common
sum channel cancels. The signs at zero have probability zero.
-/
open ProbabilityTheory MeasureTheory Set Filter Topology Real
open scoped RealInnerProductSpace
noncomputable section
namespace MemDyn.Exchange

theorem contrast (α β u v : ℝ) :
    (α*u + β*v) - (β*u + α*v) = (α-β)*(u-v) := by ring

theorem invert {α β : ℝ} (hα : 0 < α) (hβ : α < β) (u v : ℝ) :
    let y := α*u + β*v
    let z := β*u + α*v
    (β*z - α*y) / (β^2 - α^2) = u ∧ (β*y - α*z) / (β^2 - α^2) = v := by
  have h : β^2 - α^2 ≠ 0 := by nlinarith
  dsimp
  constructor <;> apply (div_eq_iff h).2 <;> ring

section Geometry
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem bisectorsOrthogonal (u v : E) (he : ‖u‖ = ‖v‖) :
    ⟪u + v, u - v⟫ = 0 := by
  rw [inner_sub_right, inner_add_left, inner_add_left, real_inner_self_eq_norm_sq,
    real_inner_self_eq_norm_sq, real_inner_comm v u, he]
  ring

theorem nearestLine (x d : E) :
    min (‖x - d‖ ^ 2) (‖x - (-d)‖ ^ 2) =
      ‖x‖ ^ 2 + ‖d‖ ^ 2 - 2 * |⟪d, x⟫| := by
  rw [norm_sub_sq_real, norm_sub_sq_real, inner_neg_right, norm_neg, real_inner_comm d x]
  rcases le_total 0 ⟪d, x⟫ with h | h
  · rw [abs_of_nonneg h, min_eq_left (by linarith)]
    ring
  · rw [abs_of_nonpos h, min_eq_right (by linarith)]
    ring

/-- The positive common factor in the likelihood cancels. -/
theorem bayesIffNearest (x u v : E) (he : ‖u‖ = ‖v‖) :
    Real.cosh ⟪v, x⟫ ≤ Real.cosh ⟪u, x⟫ ↔
      min (‖x - u‖ ^ 2) (‖x - (-u)‖ ^ 2) ≤
      min (‖x - v‖ ^ 2) (‖x - (-v)‖ ^ 2) := by
  rw [Real.cosh_le_cosh, nearestLine, nearestLine, he]
  constructor <;> intro h <;> linarith

theorem assignmentAverage (x : ℝ) :
    (Real.exp x + Real.exp (-x)) / 2 = Real.cosh x := (Real.cosh_eq x).symm

theorem decision (x u v : E) :
    |⟪v, x⟫| ≤ |⟪u, x⟫| ↔
      0 ≤ ⟪u + v, x⟫ * ⟪u - v, x⟫ := by
  rw [inner_add_left, inner_sub_left, ← sq_le_sq]
  constructor <;> intro h <;> nlinarith

theorem fittedMargin (x μ v w : E) :
    ‖x - w‖ ^ 2 ≤ ‖x - v‖ ^ 2 ↔
      ‖w - v‖ ^ 2 / 2 - ⟪w - v, μ - v⟫ ≤ ⟪w - v, x - μ⟫ := by
  have gain := lossReduction (x - v) (w - v)
  rw [sub_sub_sub_cancel_right, real_inner_comm (w - v) (x - v)] at gain
  have split : ⟪w - v, x - v⟫ = ⟪w - v, x - μ⟫ + ⟪w - v, μ - v⟫ := by
    rw [← inner_add_right, sub_add_sub_cancel]
  rw [split] at gain
  constructor <;> intro h <;> linarith
end Geometry

def normal : Measure ℝ := gaussianReal 0 1
instance : IsProbabilityMeasure normal := by unfold normal; infer_instance
def Φ (x : ℝ) := normal.real (Iic x)

theorem phiZero : Φ 0 = 1 / 2 := by
  have sym : normal.map (fun x => -x) = normal := by
    unfold normal
    rw [gaussianReal_map_neg, neg_zero]
  have h : normal.real (Iic 0) = normal.real (Ici 0) := by
    rw [Measure.real_def, ← sym, Measure.map_apply (by fun_prop) measurableSet_Iic, sym]
    congr 1
    congr 1
    ext x
    simp
  have h₀ : normal.real (Ici 0) = normal.real (Ioi 0) := by
    unfold normal
    let := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
    exact measureReal_congr Ioi_ae_eq_Ici.symm
  have h₁ := measureReal_compl (μ := normal) (measurableSet_Iic (a := (0 : ℝ)))
  rw [compl_Iic, probReal_univ] at h₁
  unfold Φ
  linarith

/-- The two independent orthogonal errors are modeled by a product measure. -/
def correct (a b : ℝ) : Set (ℝ × ℝ) :=
  (Iic a ×ˢ Iic b) ∪ ((Iic a)ᶜ ×ˢ (Iic b)ᶜ)

def accuracy (r θ : ℝ) :=
  1/2 + 2 * (Φ (r * Real.cos (θ/2)) - 1/2) * (Φ (r * Real.sin (θ/2)) - 1/2)

theorem recoveryProbability (r θ : ℝ) :
    (normal.prod normal).real
      (correct (r * Real.cos (θ/2)) (r * Real.sin (θ/2))) = accuracy r θ := by
  unfold correct accuracy Φ
  rw [measureReal_union, measureReal_prod_prod, measureReal_prod_prod,
    measureReal_compl measurableSet_Iic, measureReal_compl measurableSet_Iic, probReal_univ]
  · ring
  · exact Set.disjoint_left.mpr (fun _ h₁ h₂ => h₂.1 h₁.1)
  · exact measurableSet_Iic.compl.prod measurableSet_Iic.compl

theorem chanceZero (θ : ℝ) : accuracy 0 θ = 1/2 := by simp [accuracy, phiZero]
theorem chanceAligned (r : ℝ) : accuracy r 0 = 1/2 := by simp [accuracy, phiZero]

theorem phiLimit : Tendsto Φ atTop (𝓝 1) := by
  change Tendsto (fun x => (normal (Iic x)).toReal) atTop (𝓝 1)
  simpa [Function.comp_def] using
    (ENNReal.tendsto_toReal (measure_ne_top normal univ)).comp (tendsto_measure_Iic_atTop normal)

theorem accuracyLimit {θ : ℝ} (hp : 0 < θ) (hb : θ ≤ Real.pi / 2) :
    Tendsto (fun r => accuracy r θ) atTop (𝓝 1) := by
  have hcos : 0 < Real.cos (θ / 2) :=
    Real.cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩
  have hsin : 0 < Real.sin (θ / 2) := Real.sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  have hl (c : ℝ) (hc : 0 < c) : Tendsto (fun r => Φ (r*c)) atTop (𝓝 1) :=
    phiLimit.comp (tendsto_id.atTop_mul_const hc)
  have h := ((hl _ hcos).sub_const (1/2)).const_mul 2
  have H := (h.mul ((hl _ hsin).sub_const (1/2))).const_add (1/2)
  convert H using 2
  <;> norm_num [accuracy]


/-- Zero ties have measure zero. Thus the product sign used by the
nearest-line rule agrees almost surely with the two rectangles. -/
theorem decisionEvent (a b : ℝ) :
    {z : ℝ × ℝ | 0 ≤ (a - z.1) * (b - z.2)} =ᵐ[normal.prod normal] correct a b := by
  have atom (x : ℝ) : ∀ᵐ y ∂normal, y ≠ x := by
    unfold normal
    let := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
    simp [ae_iff]
  have nz : ∀ᵐ z : ℝ × ℝ ∂normal.prod normal, z.1 ≠ a ∧ z.2 ≠ b := by
    rw [Measure.ae_prod_iff_ae_ae (by measurability)]
    filter_upwards [atom a] with x hx
    filter_upwards [atom b] with y hy
    exact ⟨hx, hy⟩
  filter_upwards [nz] with z hz
  simp only [correct, mem_union, mem_prod, mem_Iic, mem_compl_iff, mul_nonneg_iff,
    sub_nonneg, sub_nonpos]
  rw [not_le, not_le]
  exact or_congr Iff.rfl (and_congr ⟨fun h => h.lt_of_ne hz.1.symm, le_of_lt⟩
    ⟨fun h => h.lt_of_ne hz.2.symm, le_of_lt⟩)

theorem signAccuracy (r θ : ℝ) :
    (normal.prod normal).real
      {z : ℝ × ℝ | 0 ≤ (r * Real.cos (θ/2) - z.1) * (r * Real.sin (θ/2) - z.2)} =
      accuracy r θ := (measureReal_congr (decisionEvent _ _)).trans (recoveryProbability _ _)

/-- The projected, negated noise along each nonzero rival difference has
the standard normal law. Dependence between rivals is unrestricted. -/
theorem rivalBound {Ω I : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] [Fintype I] (noise : I → Ω → ℝ)
    (meas : ∀ i, Measurable (noise i)) (law : ∀ i, μ.map (noise i) = normal)
    (margin : I → ℝ) (err : Set Ω)
    (crosses : ∀ ω ∈ err, ∃ i, noise i ω ≤ margin i) :
    μ.real err ≤ min 1 (∑ i, Φ (margin i)) := by
  let A := fun i => noise i ⁻¹' Iic (margin i)
  have sub : err ⊆ ⋃ i, A i := fun ω h => mem_iUnion.mpr (crosses ω h)
  refine le_min (by simp) ?_
  apply (measureReal_mono sub).trans
  apply (measureReal_iUnion_fintype_le A).trans
  apply Finset.sum_le_sum
  intro i _
  unfold Φ A
  rw [Measure.real_def, Measure.real_def, ← Measure.map_apply (meas i) measurableSet_Iic, law]

end MemDyn.Exchange
