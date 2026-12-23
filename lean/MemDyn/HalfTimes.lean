module

public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.Positivity

@[expose] public section

/-! # Proposition 2 (Appendix A.8)

Both directions are normalized as progress from zero to one.
A and B are primitives of the rates along a solution. No comparison
between the two stages of a channel is imposed.
-/
open Set Filter Topology
noncomputable section
namespace MemDyn

structure Step where
  x : ℝ → ℝ
  v : ℝ → ℝ
  a : ℝ → ℝ
  b : ℝ → ℝ
  A : ℝ → ℝ
  B : ℝ → ℝ
  m : ℝ
  pos : 0 < m
  lowA : ∀ t, 0 ≤ t → m ≤ a t
  lowB : ∀ t, 0 ≤ t → m ≤ b t
  x0 : x 0 = 0
  v0 : v 0 = 0
  dx : ∀ t, 0 ≤ t → HasDerivAt x (a t * (1 - x t)) t
  dv : ∀ t, 0 ≤ t → HasDerivAt v (b t * (x t - v t)) t
  dA : ∀ t, 0 ≤ t → HasDerivAt A (a t) t
  dB : ∀ t, 0 ≤ t → HasDerivAt B (b t) t

private theorem increasing {f d : ℝ → ℝ} (hd : ∀ t, 0 ≤ t → HasDerivAt f (d t) t)
    (hp : ∀ t, 0 < t → 0 < d t) : StrictMonoOn f (Ici 0) := by
  apply strictMonoOn_of_deriv_pos (convex_Ici _)
  · exact fun t ht => (hd t ht).continuousAt.continuousWithinAt
  · intro t ht
    rw [interior_Ici, mem_Ioi] at ht
    rw [(hd t ht.le).deriv]
    exact hp t ht

/-- Positive integrating factor comparison on a finite interval. -/
theorem comparison {f d A a : ℝ → ℝ} {T : ℝ} (hT : 0 ≤ T)
    (h0 : 0 ≤ f 0) (hf : ∀ t, 0 ≤ t → HasDerivAt f (d t) t)
    (ha : ∀ t, 0 ≤ t → HasDerivAt A (a t) t)
    (hs : ∀ t ∈ Icc 0 T, 0 ≤ d t + a t * f t) : 0 ≤ f T := by
  let g := fun t => Real.exp (A t) * f t
  have dg (t : ℝ) (ht : 0 ≤ t) :
      HasDerivAt g (Real.exp (A t) * (d t + a t * f t)) t := by
    convert (ha t ht).exp.mul (hf t ht) using 1
    ring
  have mono : MonotoneOn g (Icc 0 T) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun t ht => (dg t ht.1).continuousAt.continuousWithinAt)
      (fun t ht => (dg t (interior_subset ht).1).differentiableAt.differentiableWithinAt) ?_
    intro t ht
    rw [(dg t (interior_subset ht).1).deriv]
    exact mul_nonneg (Real.exp_pos _).le (hs t (interior_subset ht))
  have h := (mul_nonneg (Real.exp_pos (A 0)).le h0).trans
    (mono (left_mem_Icc.mpr hT) (right_mem_Icc.mpr hT) hT)
  exact nonneg_of_mul_nonneg_right h (Real.exp_pos _)

/-- A derivative bounded below by a positive constant eventually forces a
crossing. This avoids assuming existence of a half-time. -/
private theorem crosses {f d : ℝ → ℝ} (hd : ∀ t, 0 ≤ t → HasDerivAt f (d t) t)
    {s c ε : ℝ} (hs : 0 ≤ s) (he : 0 < ε)
    (bound : ∀ t, s ≤ t → f t ≤ c → ε ≤ d t) : ∃ t ≥ s, c < f t := by
  by_contra! h
  let t := s + (c - f s + 1) / ε
  have hcs := h s le_rfl
  have ht : s ≤ t := le_add_of_nonneg_right (div_nonneg (by linarith) he.le)
  have H := (convex_Ici s).mul_sub_le_image_sub_of_le_deriv (f := f) (C := ε)
    (fun x hx => (hd x (hs.trans hx)).continuousAt.continuousWithinAt)
    (fun x hx => (hd x (hs.trans (interior_subset hx))).differentiableAt.differentiableWithinAt)
    (fun x hx => by
      have hxs : s ≤ x := interior_subset hx
      rw [(hd x (hs.trans hxs)).deriv]
      exact bound x hxs (h x hxs))
    s self_mem_Ici t ht ht
  have eq : ε * (t - s) = c - f s + 1 := by
    dsimp [t]
    field_simp
    ring
  linarith [h t ht]

namespace Step
variable (p : Step)

theorem firstBelow {t : ℝ} (ht : 0 ≤ t) : p.x t < 1 := by
  let g := fun s => Real.exp (p.A s) * (1 - p.x s)
  have dg (s : ℝ) (hs : 0 ≤ s) : HasDerivAt g 0 s := by
    convert (p.dA s hs).exp.mul ((p.dx s hs).const_sub 1) using 1
    ring
  have h : MonotoneOn g (Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici _)
      (fun s hs => (dg s hs).continuousAt.continuousWithinAt)
      (fun s hs => (dg s (interior_subset hs)).differentiableAt.differentiableWithinAt)
      (fun s hs => (dg s (interior_subset hs)).deriv.ge)
  have h0 : 0 < g 0 := by simp [g, p.x0, Real.exp_pos]
  exact sub_pos.mp (pos_of_mul_pos_right (h0.trans_le (h self_mem_Ici ht ht)) (Real.exp_pos _).le)

theorem gap {t : ℝ} (ht : 0 < t) : p.v t < p.x t := by
  let g := fun s => Real.exp (p.B s) * (p.x s - p.v s)
  have dg (s : ℝ) (hs : 0 ≤ s) :
      HasDerivAt g (Real.exp (p.B s) * (p.a s * (1 - p.x s))) s := by
    convert (p.dB s hs).exp.mul ((p.dx s hs).fun_sub (p.dv s hs)) using 1
    ring
  have inc : StrictMonoOn g (Ici 0) := increasing dg (fun s hs =>
    mul_pos (Real.exp_pos _) (mul_pos (p.pos.trans_le (p.lowA s hs.le))
      (sub_pos.mpr (p.firstBelow hs.le))))
  have h0 : g 0 = 0 := by simp [g, p.x0, p.v0]
  have h := inc (show (0 : ℝ) ∈ Ici 0 from self_mem_Ici) ht.le ht
  rw [h0] at h
  exact sub_pos.mp (pos_of_mul_pos_right h (Real.exp_pos _).le)

theorem gapWeak {t : ℝ} (ht : 0 ≤ t) : p.v t ≤ p.x t := by
  rcases ht.eq_or_lt with rfl | h
  · simp [p.x0, p.v0]
  exact (p.gap h).le

theorem firstIncreasing : StrictMonoOn p.x (Ici 0) :=
  increasing p.dx fun t ht => mul_pos (p.pos.trans_le (p.lowA t ht.le))
    (sub_pos.mpr (p.firstBelow ht.le))

theorem secondIncreasing : StrictMonoOn p.v (Ici 0) :=
  increasing p.dv fun t ht => mul_pos (p.pos.trans_le (p.lowB t ht.le))
    (sub_pos.mpr (p.gap ht))

theorem eventuallyAbove {c : ℝ} (hc : c < 1) : ∀ᶠ t in atTop, c < p.v t := by
  let ε := (1 - c) / 2
  have he : 0 < ε := by unfold ε; linarith
  obtain ⟨s, hs, hsx⟩ := crosses p.dx (s := 0) (c := c + ε) le_rfl (mul_pos p.pos he)
    (fun t ht h => mul_le_mul (p.lowA t ht) (by unfold ε at *; linarith) he.le
      (p.pos.le.trans (p.lowA t ht)))
  obtain ⟨u, hu, huv⟩ := crosses p.dv (c := c) hs (mul_pos p.pos he) (by
    intro t ht h
    have hst := p.firstIncreasing.monotoneOn hs (hs.trans ht) ht
    exact mul_le_mul (p.lowB t (hs.trans ht)) (by linarith) he.le
      (p.pos.le.trans (p.lowB t (hs.trans ht))))
  filter_upwards [eventually_ge_atTop u] with t ht
  exact huv.trans_le (p.secondIncreasing.monotoneOn (hs.trans hu) (hs.trans (hu.trans ht)) ht)

theorem unitLimit : Tendsto p.v atTop (𝓝 1) := by
  refine tendsto_order.2 ⟨fun c hc => p.eventuallyAbove hc, fun c hc => ?_⟩
  filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
  exact (p.gapWeak ht).trans_lt ((p.firstBelow ht).trans hc)

/-- The triangular comparison requires rate ordering only up to T. -/
theorem faster (q : Step) {T : ℝ} (hT : 0 ≤ T)
    (ha : ∀ t ∈ Icc 0 T, q.a t ≤ p.a t) (hb : ∀ t ∈ Icc 0 T, q.b t ≤ p.b t) :
    q.v T ≤ p.v T := by
  have hx (t : ℝ) (ht : t ∈ Icc 0 T) : q.x t ≤ p.x t := by
    apply sub_nonneg.mp
    refine comparison (f := fun s => p.x s - q.x s) ht.1 (by simp [p.x0, q.x0])
      (fun s hs => (p.dx s hs).sub (q.dx s hs)) p.dA ?_
    intro s hs
    have h := mul_nonneg (sub_nonneg.mpr (ha s ⟨hs.1, hs.2.trans ht.2⟩))
      (sub_nonneg.mpr (q.firstBelow hs.1).le)
    linarith
  apply sub_nonneg.mp
  refine comparison (f := fun s => p.v s - q.v s) hT (by simp [p.v0, q.v0])
    (fun s hs => (p.dv s hs).sub (q.dv s hs)) p.dB ?_
  intro s hs
  have h₁ := mul_nonneg (sub_nonneg.mpr (hb s hs)) (sub_nonneg.mpr (q.gapWeak hs.1))
  have h₂ := mul_nonneg (p.pos.le.trans (p.lowB s hs.1)) (sub_nonneg.mpr (hx s hs))
  linarith

theorem complementary (q : Step) (ha : p.a = q.a) (hb : p.b = q.b)
    {t : ℝ} (ht : 0 ≤ t) : p.v t = q.v t := by
  exact le_antisymm (q.faster p ht (by simp [ha]) (by simp [hb]))
    (p.faster q ht (by simp [ha]) (by simp [hb]))

end Step

section Mixture
variable {I : Type} [Fintype I]

structure Weights (I : Type) [Fintype I] where
  w : I → ℝ
  nonneg : ∀ i, 0 ≤ w i
  total : ∑ i, w i = 1

variable (w : Weights I) (p q : I → Step)

def progress (t : ℝ) := ∑ i, w.w i * (p i).v t

theorem progressStrict : StrictMonoOn (progress w p) (Ici 0) := by
  intro x hx y hy hxy
  obtain ⟨i, _, hi⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show (∑ i, w.w i) ≠ 0 by rw [w.total]; norm_num)
  exact Finset.sum_lt_sum
    (fun j _ => mul_le_mul_of_nonneg_left ((p j).secondIncreasing hx hy hxy).le (w.nonneg j))
    ⟨i, Finset.mem_univ _, mul_lt_mul_of_pos_left ((p i).secondIncreasing hx hy hxy)
      (lt_of_le_of_ne (w.nonneg i) (Ne.symm hi))⟩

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
  apply Finset.sum_le_sum
  intro i _
  rcases (w.nonneg i).eq_or_lt with hz|hp
  · simp [← hz]
  exact mul_le_mul_of_nonneg_left ((p i).faster (q i) hT (h i hp).1 (h i hp).2) hp.le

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
