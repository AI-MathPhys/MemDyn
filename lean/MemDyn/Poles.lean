module

public import MemDyn.Channels
public import Mathlib.Analysis.Analytic.Constructions
public import Mathlib.Analysis.Analytic.Uniqueness

@[expose] public section

/-! # Identifying poles from positive frequencies

Equality at negative frequencies is unnecessary. Clear a common denominator
on the positive axis, then evaluate the resulting analytic identity at a pole.
-/
open Filter Topology
noncomputable section
namespace MemDyn

variable {I J K : Type} [Fintype I] [Fintype K]

private def cleared (D : Finset ℝ) (r : I → ℝ) (c : I → J → ℝ) (j : J) (s : ℝ) :=
  ∑ i, c i j * ∏ p ∈ D.erase (r i), (s+p)

private theorem analyticCleared (D : Finset ℝ) (r : I → ℝ) (c : I → J → ℝ) (j : J) :
    AnalyticOnNhd ℝ (cleared D r c j) Set.univ := by
  intro x _
  unfold cleared
  apply Finset.analyticAt_fun_sum
  intro i _
  apply analyticAt_const.mul
  apply Finset.analyticAt_fun_prod
  exact fun _ _ => analyticAt_id.add analyticAt_const

private theorem clearEq (D : Finset ℝ) (r : I → ℝ) (c : I → J → ℝ) (j : J)
    (sub : ∀ i, r i ∈ D) (pos : ∀ i, 0 < r i) {s : ℝ} (hs : 0 < s) :
    cleared D r c j s = spectrum r c s j * ∏ p ∈ D, (s+p) := by
  unfold spectrum cleared
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← D.mul_prod_erase (fun p => s+p) (sub i), ← mul_assoc,
    div_mul_cancel₀ _ (add_pos hs (pos i)).ne']

/-- The total vector residue at each rate is determined, even when a
candidate representation uses a different indexing set. -/
theorem residueFromPositive (r : I → ℝ) (q : K → ℝ) (c : I → J → ℝ) (d : K → J → ℝ)
    (hr : ∀ i, 0 < r i) (hq : ∀ k, 0 < q k)
    (he : ∀ s, 0 < s → spectrum r c s = spectrum q d s) (p : ℝ) (j : J) :
    (∑ i, if r i = p then c i j else 0) = ∑ k, if q k = p then d k j else 0 := by
  let D := Finset.univ.image r ∪ Finset.univ.image q
  have sr (i) : r i ∈ D := Finset.mem_union_left _ (Finset.mem_image_of_mem _ (Finset.mem_univ i))
  have sq (k) : q k ∈ D := Finset.mem_union_right _ (Finset.mem_image_of_mem _ (Finset.mem_univ k))
  have eq : cleared D r c j (-p) = cleared D q d j (-p) := by
    refine (analyticCleared D r c j).eqOn_of_preconnected_of_eventuallyEq
      (analyticCleared D q d j) isPreconnected_univ (Set.mem_univ 1) ?_ (Set.mem_univ _)
    filter_upwards [lt_mem_nhds (show (0 : ℝ) < 1 by norm_num)] with s hs
    rw [clearEq _ _ _ _ sr hr hs, clearEq _ _ _ _ sq hq hs, he s hs]
  by_cases hp : p ∈ D
  · let a := ∏ t ∈ D.erase p, (-p+t)
    have ha : a ≠ 0 := Finset.prod_ne_zero_iff.mpr (by
      intro t ht e
      exact (Finset.mem_erase.mp ht).1 (by linarith))
    have eval {A : Type} [Fintype A] (u : A → ℝ) (w : A → J → ℝ) :
        cleared D u w j (-p) = (∑ i, if u i = p then w i j else 0) * a := by
      unfold cleared
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      split
      · next h => rw [h]
      · next h =>
        rw [Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨Ne.symm h, hp⟩) (neg_add_cancel p),
          mul_zero, zero_mul]
    rw [eval, eval] at eq
    exact mul_right_cancel₀ ha eq
  · have h₁ (i) : r i ≠ p := fun h => hp (h ▸ sr i)
    have h₂ (k) : q k ≠ p := fun h => hp (h ▸ sq k)
    simp [h₁, h₂]

theorem visibleFromPositive (r : I → ℝ) (q : K → ℝ) (c : I → J → ℝ) (d : K → J → ℝ)
    (hr : ∀ i, 0 < r i) (hq : ∀ k, 0 < q k) (inj : Function.Injective r)
    (he : ∀ s, 0 < s → spectrum r c s = spectrum q d s)
    (i : I) (j : J) (hv : c i j ≠ 0) : ∃ k, q k = r i := by
  classical
  by_contra! h
  have e := residueFromPositive r q c d hr hq he (r i) j
  simp [inj.eq_iff, h, hv] at e

theorem matchingFromPositive (r : I → ℝ) (P : Pairing I)
    (pos : ∀ i, 0 < r i) (inj : Function.Injective r) (c : I → J → ℝ) :
    (∃ B : I → J → ℝ, (∀ i, B (P.mate i) = B i) ∧
      ∀ s, 0 < s → ∀ j, (∑ i, B i j * transfer (r i) (r (P.mate i)) s) / 2 =
        spectrum r c s j) ↔ ∀ i, c (P.mate i) = -c i := by
  classical
  rw [← compatibleIff r P pos inj c]
  constructor
  · rintro ⟨B, hb, H⟩
    refine ⟨B, hb, ?_⟩
    have he (s : ℝ) (hs : 0 < s) : spectrum r (residues r P B) s = spectrum r c s := by
      funext j
      rw [pairedTransfer r P inj B hb s (fun i => (add_pos hs (pos i)).ne') j, H s hs]
    have eq : residues r P B = c := by
      funext i j
      simpa [inj.eq_iff] using residueFromPositive r r _ _ pos pos he (r i) j
    rw [eq]
  · rintro ⟨B, hb, H⟩
    refine ⟨B, hb, fun s hs j => ?_⟩
    rw [← pairedTransfer r P inj B hb s (fun i => (add_pos hs (pos i)).ne') j, H]

/-- The direct term survives the infinite-frequency limit. -/
theorem directLimit (r : I → ℝ) (c : I → J → ℝ) (D : J → ℝ) (j : J) :
    Tendsto (fun s => D j + spectrum r c s j) atTop (𝓝 (D j)) := by
  have h (i : I) : Tendsto (fun s => c i j / (s + r i)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right _ _ tendsto_id)
  simpa [spectrum] using (tendsto_finsetSum Finset.univ (fun i _ => h i)).const_add (D j)

end MemDyn
