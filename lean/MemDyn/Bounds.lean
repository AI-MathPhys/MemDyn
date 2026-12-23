module

public import MemDyn.Dynamics.Step

@[expose] public section

/-! # Appendix A.3. Bounds along solutions

The two stages and the target use the same absolute-value comparison.
-/
open Set Real
noncomputable section
namespace MemDyn

/-- Propagate an exponentially decaying input excess through one stage.
Setting E = 0 gives the first-stage estimate without an upper rate bound. -/
theorem stageBound {x a A u : ℝ → ℝ} {m E H M T : ℝ}
    (hT : 0 ≤ T) (hE : 0 ≤ E) (hH : 0 ≤ H) (hm : 0 < m) (hM : 0 ≤ M)
    (ha : ∀ t, 0 ≤ t → m ≤ a t) (hb : ∀ t, 0 ≤ t → a t * E ≤ M * E)
    (hd : ∀ t, 0 ≤ t → HasDerivAt A (a t) t)
    (hx : ∀ t, 0 ≤ t → HasDerivAt x (a t * (u t - x t)) t)
    (hu : ∀ t, 0 ≤ t → |u t| ≤ 1 + exp (-m*t) * E)
    (hi : |x 0| ≤ 1 + H) :
    |x T| ≤ 1 + exp (-m*T) * (H + M*T*E) := by
  let b := fun t => 1 + exp (-m*t) * (H + M*t*E)
  let db := fun t => exp (-m*t) * (-m * (H + M*t*E) + M*E)
  refine absBarrier (b := b) (db := db) hT (by simpa [b] using hi) hx ?_ hd ?_
  · intro t _
    have e := ((hasDerivAt_id' t).const_mul (-m)).exp
    have l := (((hasDerivAt_id' t).const_mul M).mul_const E).const_add H
    convert (e.mul l).const_add 1 using 1
    unfold db
    ring
  · intro t ht
    have ht' := ht.1
    have pos := hm.le.trans (ha t ht')
    rw [mul_sub, sub_add_cancel, abs_mul, abs_of_nonneg pos]
    have p := mul_nonneg (sub_nonneg.mpr (ha t ht'))
      (mul_nonneg (exp_pos (-m*t)).le (show 0 ≤ H + M*t*E by positivity))
    have q := mul_le_mul_of_nonneg_left (hu t ht') pos
    have r := mul_le_mul_of_nonneg_left (hb t ht') (exp_pos (-m*t)).le
    unfold db b
    linarith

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
  have first (t : ℝ) (ht : 0 ≤ t) : |z t| ≤ 1 + exp (-m*t)*E := by
    simpa using stageBound (u := u) (x := z) (E := 0) (M := 0) ht le_rfl hE hm le_rfl
      ha (by simp) dA dz (by simpa using hu) hz
  exact ⟨first T hT, stageBound (x := h) (u := z) hT hE hH hm hM hb
    (fun t ht => mul_le_mul_of_nonneg_right (hub t ht) hE) dB dh first hh⟩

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
  refine absBarrier (b := bound) hT (by simp [bound]) dy (fun t _ => db t) A ?_
  intro t ht
  simpa only [sub_add_cancel] using hp t ht.1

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
