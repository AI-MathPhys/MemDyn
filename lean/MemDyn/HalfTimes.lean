module

public import MemDyn.Dynamics.Step
public import MemDyn.Core.Weights

@[expose] public section

/-! # Proposition 2. Weighted loading and recovery half-times -/
open Set Filter Topology
noncomputable section
namespace MemDyn

section Mixture
variable {I : Type} [Fintype I]
variable (w : Weights I) (p q : I → Step)

def progress (t : ℝ) := ∑ i, w.w i * (p i).v t

theorem progressStrict : StrictMonoOn (progress w p) (Ici 0) := by
  intro x hx y hy hxy
  exact w.sum_lt_sum (f := fun i => (p i).v x) (g := fun i => (p i).v y)
    fun i _ => (p i).secondIncreasing hx hy hxy

theorem progressZero : progress w p 0 = 0 := by simp [progress, Step.v0]

theorem progressLimit : Tendsto (progress w p) atTop (𝓝 1) := by
  unfold progress
  simpa [w.total] using tendsto_finsetSum Finset.univ
    (fun i _ => ((p i).unitLimit).const_mul (w.w i))

def Midpoint (t : ℝ) := 0 < t ∧ progress w p t = 1/2

theorem uniqueMidpoint : ∃! t, Midpoint w p t := by
  obtain ⟨b, hb, hb'⟩ := ((eventually_ge_atTop (0 : ℝ)).and
    ((progressLimit w p).eventually (lt_mem_nhds (show (1 : ℝ)/2 < 1 by norm_num)))).exists
  have hcont : ContinuousOn (progress w p) (Icc 0 b) := by
    exact continuousOn_finsetSum _ fun i _ => continuousOn_const.mul
      (fun t ht => ((p i).dv t ht.1).continuousAt.continuousWithinAt)
  obtain ⟨t, ht, h⟩ := intermediate_value_Icc hb hcont
    (show (1 : ℝ)/2 ∈ Icc (progress w p 0) (progress w p b) from
      ⟨by rw [progressZero]; norm_num, le_of_lt hb'⟩)
  have pos : 0 < t := lt_of_le_of_ne ht.1 (by
    intro e
    rw [← e, progressZero] at h
    norm_num at h)
  exact ⟨t, ⟨pos, h⟩, fun s hs => (progressStrict w p).injOn hs.1.le ht.1
    (hs.2.trans h.symm)⟩

/-- Exact direction criterion of Appendix A.8. -/
theorem halfSign {L F : ℝ} (hL : Midpoint w p L) (hF : Midpoint w q F) :
    (1 ≤ F/L ↔ progress w q L ≤ progress w p L) ∧
    (F/L ≤ 1 ↔ progress w p L ≤ progress w q L) := by
  have eq := hL.2.trans hF.2.symm
  rw [eq, (progressStrict w q).le_iff_le hL.1.le hF.1.le,
    (progressStrict w q).le_iff_le hF.1.le hL.1.le,
    le_div_iff₀ hL.1, div_le_iff₀ hL.1, one_mul]
  simp

def FasterUntil (T : ℝ) := ∀ i, 0 < w.w i →
  (∀ s ∈ Icc 0 T, (q i).a s ≤ (p i).a s) ∧
  (∀ s ∈ Icc 0 T, (q i).b s ≤ (p i).b s)

theorem progressOrder {T : ℝ} (hT : 0 ≤ T) (h : FasterUntil w p q T) :
    progress w q T ≤ progress w p T := by
  exact w.sum_le_sum (f := fun i => (q i).v T) (g := fun i => (p i).v T)
    fun i hp => (p i).faster (q i) hT (h i hp).1 (h i hp).2

theorem halfOrder {L F : ℝ} (hL : Midpoint w p L) (hF : Midpoint w q F) :
    (FasterUntil w p q L → 1 ≤ F/L) ∧ (FasterUntil w q p L → F/L ≤ 1) :=
  ⟨fun h => (halfSign w p q hL hF).1.mpr (progressOrder w p q hL.1.le h),
   fun h => (halfSign w p q hL hF).2.mpr (progressOrder w q p hL.1.le h)⟩

theorem equalRates {L F : ℝ} (hL : Midpoint w p L) (hF : Midpoint w q F)
    (ha : ∀ i, (p i).a = (q i).a) (hb : ∀ i, (p i).b = (q i).b) : F/L = 1 := by
  obtain ⟨h₁, h₂⟩ := halfOrder w p q hL hF
  apply le_antisymm
  · apply h₂
    intro i _
    simp [ha i, hb i]
  · apply h₁
    intro i _
    simp [ha i, hb i]

end Mixture
end MemDyn
