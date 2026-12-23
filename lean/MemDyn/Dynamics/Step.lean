module

public import MemDyn.Dynamics.Comparison

@[expose] public section

/-! # Single-channel step response

Both directions are normalized as progress from zero to one.
A and B are primitives of the two rates along the solution.
-/
open Set Filter Topology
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
  have h := weightedComparison (f := fun s => 1 - p.x s)
    (d := fun s => -(p.a s * (1 - p.x s))) ht
    (fun s hs => (p.dx s hs).const_sub 1) p.dA (by intro s _; simp)
  have h0 : 0 < Real.exp (p.A 0) * (1 - p.x 0) := by simp [p.x0, Real.exp_pos]
  exact sub_pos.mp (pos_of_mul_pos_right (h0.trans_le h) (Real.exp_pos _).le)

theorem gap {t : ℝ} (ht : 0 < t) : p.v t < p.x t := by
  let g := fun s => Real.exp (p.B s) * (p.x s - p.v s)
  have dg (s : ℝ) (hs : 0 ≤ s) :
      HasDerivAt g (Real.exp (p.B s) * (p.a s * (1 - p.x s))) s := by
    convert integratingFactor (p.dB s hs) ((p.dx s hs).fun_sub (p.dv s hs)) using 1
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
  have hx (t : ℝ) (ht : t ∈ Icc 0 T) : q.x t ≤ p.x t :=
    relaxationOrder (u := fun _ => 1) (v := fun _ => 1) ht.1 (by simp [p.x0, q.x0])
      p.dx q.dx p.dA (fun s hs => p.pos.le.trans (p.lowA s hs.1))
      (fun s hs => ha s ⟨hs.1, hs.2.trans ht.2⟩) (fun _ _ => le_rfl)
      (fun _ hs => (q.firstBelow hs.1).le)
  exact relaxationOrder hT (by simp [p.v0, q.v0]) p.dv q.dv p.dB
    (fun s hs => p.pos.le.trans (p.lowB s hs.1)) hb hx (fun _ hs => q.gapWeak hs.1)

theorem complementary (q : Step) (ha : p.a = q.a) (hb : p.b = q.b)
    {t : ℝ} (ht : 0 ≤ t) : p.v t = q.v t := by
  exact le_antisymm (q.faster p ht (by simp [ha]) (by simp [hb]))
    (p.faster q ht (by simp [ha]) (by simp [hb]))

end Step

end MemDyn
