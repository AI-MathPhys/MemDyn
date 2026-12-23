module

public import MemDyn.HalfTimes

@[expose] public section

/-! # Appendix A.3. Bounds along solutions

We use integrating-factor comparison with explicit upper barriers. Applying
the same lemma to a negated signal gives the lower bound.
-/
open Set Real
noncomputable section
namespace MemDyn

private theorem upperBarrier {x a A u : ℝ → ℝ} {m E H M T : ℝ}
    (hT : 0 ≤ T) (hE : 0 ≤ E) (hH : 0 ≤ H) (hm : 0 < m) (hM : 0 ≤ M)
    (ha : ∀ t, 0 ≤ t → m ≤ a t) (hb : ∀ t, 0 ≤ t → a t * E ≤ M * E)
    (hd : ∀ t, 0 ≤ t → HasDerivAt A (a t) t)
    (hx : ∀ t, 0 ≤ t → HasDerivAt x (a t * (u t - x t)) t)
    (hu : ∀ t, 0 ≤ t → u t ≤ 1 + exp (-m*t) * E)
    (hi : x 0 ≤ 1 + H) :
    x T ≤ 1 + exp (-m*T) * (H + M*T*E) := by
  let d := fun t => exp (-m*t) * (-m * (H + M*t*E) + M*E) - a t * (u t - x t)
  apply sub_nonneg.mp
  refine comparison (f := fun t => 1 + exp (-m*t) * (H + M*t*E) - x t)
    (d := d) hT (by simpa using sub_nonneg.mpr hi) ?_ hd ?_
  · intro t ht
    have e := ((hasDerivAt_id' t).const_mul (-m)).exp
    have l := (((hasDerivAt_id' t).const_mul M).mul_const E).const_add H
    convert ((e.mul l).const_add 1).sub (hx t ht) using 1
    unfold d
    ring
  · intro t ht
    have ht' := ht.1
    have p := mul_nonneg (sub_nonneg.mpr (ha t ht'))
      (mul_nonneg (exp_pos (-m*t)).le (show 0 ≤ H + M*t*E by positivity))
    have q := mul_le_mul_of_nonneg_left (hu t ht') (hm.le.trans (ha t ht'))
    have r := mul_le_mul_of_nonneg_left (hb t ht') (exp_pos (-m*t)).le
    unfold d
    linarith

set_option maxHeartbeats 600000 in
theorem cascadeBounds {z h u a b A B : ℝ → ℝ} {m M E H : ℝ}
    (hm : 0 < m) (hM : 0 ≤ M) (hE : 0 ≤ E) (hH : 0 ≤ H)
    (ha : ∀ t, 0 ≤ t → m ≤ a t) (hb : ∀ t, 0 ≤ t → m ≤ b t)
    (hub : ∀ t, 0 ≤ t → b t ≤ M)
    (dA : ∀ t, 0 ≤ t → HasDerivAt A (a t) t)
    (dB : ∀ t, 0 ≤ t → HasDerivAt B (b t) t)
    (dz : ∀ t, 0 ≤ t → HasDerivAt z (a t * (u t - z t)) t)
    (dh : ∀ t, 0 ≤ t → HasDerivAt h (b t * (z t - h t)) t)
    (hu : ∀ t, 0 ≤ t → |u t| ≤ 1)
    (hz : |z 0| ≤ 1 + E) (hh : |h 0| ≤ 1 + H) (T : ℝ) (hT : 0 ≤ T) :
    |z T| ≤ 1 + exp (-m*T)*E ∧ |h T| ≤ 1 + exp (-m*T)*(H + M*T*E) := by
  have neg {x w r : ℝ → ℝ} (dx : ∀ t, 0 ≤ t → HasDerivAt x (r t * (w t - x t)) t)
      (t : ℝ) (ht : 0 ≤ t) :
      HasDerivAt (fun s => -x s) (r t * (-w t - -x t)) t := by
    convert (dx t ht).neg using 1
    ring
  have first (t : ℝ) (ht : 0 ≤ t) : |z t| ≤ 1 + exp (-m*t)*E := by
    apply abs_le.mpr
    constructor
    · apply neg_le.mp
      simpa using upperBarrier (x := fun s => -z s) (u := fun s => -u s) ht (le_refl (0 : ℝ)) hE hm
        (le_refl (0 : ℝ)) ha (by simp) dA (neg dz)
        (by intro s hs; simpa using (neg_le_abs (u s)).trans (hu s hs))
        ((neg_le_abs _).trans hz)
    · simpa using upperBarrier (x := z) (u := u) ht (le_refl (0 : ℝ)) hE hm (le_refl (0 : ℝ)) ha
        (by simp) dA dz (by intro s hs; simpa using (le_abs_self _).trans (hu s hs))
        ((le_abs_self _).trans hz)
  have bound := fun t ht => mul_le_mul_of_nonneg_right (hub t ht) hE
  refine ⟨first T hT, abs_le.mpr ⟨neg_le.mp ?_, ?_⟩⟩
  · exact upperBarrier (x := fun s => -h s) (u := fun s => -z s) hT hE hH hm hM hb bound dB (neg dh)
      (fun s hs => (neg_le_abs _).trans (first s hs)) ((neg_le_abs _).trans hh)
  · exact upperBarrier (x := h) (u := z) hT hE hH hm hM hb bound dB dh
      (fun s hs => (le_abs_self _).trans (first s hs)) ((le_abs_self _).trans hh)


/-- Target bound with an arbitrary drive bounded in magnitude by P. -/
theorem targetBound {y p : ℝ → ℝ} {δ P T : ℝ} (hδ : 0 < δ) (hT : 0 ≤ T)
    (dy : ∀ t, 0 ≤ t → HasDerivAt y (p t - δ * y t) t)
    (hp : ∀ t, 0 ≤ t → |p t| ≤ P) :
    |y T| ≤ exp (-δ*T) * |y 0| + (1 - exp (-δ*T)) * P / δ := by
  let bound := fun t => exp (-δ*t) * |y 0| + (1 - exp (-δ*t)) * P / δ
  have db (t : ℝ) : HasDerivAt bound (P - δ * bound t) t := by
    have e := ((hasDerivAt_id' t).const_mul (-δ)).exp
    convert (e.mul_const |y 0|).add (((e.const_sub 1).mul_const P).div_const δ) using 1
    unfold bound
    field_simp
    ring
  have A (t : ℝ) (_ : 0 ≤ t) : HasDerivAt (fun s => δ*s) δ t := by
    simpa using (hasDerivAt_id' t).const_mul δ
  apply abs_le.mpr
  constructor
  · apply sub_nonneg.mp
    rw [sub_neg_eq_add, add_comm]
    apply comparison (f := fun t => bound t + y t)
      (d := fun t => P - δ*bound t + (p t - δ*y t)) hT _ (fun t ht => (db t).add (dy t ht)) A
    · intro t ht
      linarith [(abs_le.mp (hp t ht.1)).1]
    · simpa [bound] using (neg_le_iff_add_nonneg.mp (neg_le_abs (y 0)))
  · apply sub_nonneg.mp
    refine comparison (f := fun t => bound t - y t)
      (d := fun t => P - δ*bound t - (p t - δ*y t)) hT ?_ (fun t ht => (db t).sub (dy t ht)) A ?_
    · simpa [bound] using sub_nonneg.mpr (le_abs_self (y 0))
    · intro t ht
      linarith [(abs_le.mp (hp t ht.1)).2]

theorem afterShutoff (p : Step) {T α b : ℝ} (hT : 0 < T) (hα : 0 < α) (hb : 0 < b) :
    0 < b * (α * p.x T - α * p.v T) :=
  mul_pos hb (sub_pos.mpr (mul_lt_mul_of_pos_left (p.gap hT) hα))

/-- Closed form in the common intrinsic clock s, even when ds/dt varies. -/
theorem intrinsicClock {s : ℝ → ℝ} {m t : ℝ} (ds : HasDerivAt s m t) :
    let x := fun u => 1 - exp (-s u)
    let v := fun u => 1 - (1+s u)*exp (-s u)
    HasDerivAt x (m*(1-x t)) t ∧ HasDerivAt v (m*(x t-v t)) t := by
  dsimp
  constructor
  · convert ds.neg.exp.const_sub 1 using 1
    simp only [Pi.neg_apply]
    ring
  · convert ((ds.const_add 1).mul ds.neg.exp).const_sub 1 using 1
    simp only [Pi.neg_apply]
    ring

/-- Duplicate channels admit different weightings at the same readout.
At the reweighted loading midpoint washout can still be below halfway. -/
theorem duplicateChannels (x y L F : ℝ) (h : (2*L+F)/3 = 1/2) (hL : 1/2 < L) :
    x + x + 2*y = 3*x - x + 2*y ∧ (L+F)/2 = (F+L)/2 ∧ (2*F+L)/3 < 1/2 := by
  exact ⟨by ring, by ring, by linarith⟩

end MemDyn
