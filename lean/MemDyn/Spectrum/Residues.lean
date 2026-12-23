module

public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith

@[expose] public section

/-! # Residues of a simple-pole expansion

Sum contributions at the same rate before asking whether a pole is
visible. Both exact equality and positive-frequency observations feed
the same uniqueness and visibility lemmas.
-/
open Filter Topology
noncomputable section
namespace MemDyn

variable {I J K : Type} [Fintype I] [Fintype K]

/-- Each index labels one pole, not one channel. Columns are observed targets. -/
def spectrum (rate : I → ℝ) (c : I → J → ℝ) (s : ℝ) (j : J) :=
  ∑ i, c i j / (s + rate i)

def totalResidue (r : I → ℝ) (c : I → J → ℝ) (p : ℝ) (j : J) :=
  ∑ i, if r i = p then c i j else 0

theorem totalResidue_at (r : I → ℝ) (c : I → J → ℝ) (inj : Function.Injective r)
    (i : I) (j : J) : totalResidue r c (r i) j = c i j := by
  classical
  simp [totalResidue, inj.eq_iff]

theorem residues_ext {r : I → ℝ} {c d : I → J → ℝ} (inj : Function.Injective r)
    (he : totalResidue r c = totalResidue r d) : c = d := by
  funext i j
  rw [← totalResidue_at r c inj i j, he, totalResidue_at r d inj]

theorem rate_mem_of_residues {r : I → ℝ} {q : K → ℝ}
    {c : I → J → ℝ} {d : K → J → ℝ} (inj : Function.Injective r)
    (he : totalResidue r c = totalResidue q d) (i : I) (j : J) (hv : c i j ≠ 0) :
    ∃ k, q k = r i := by
  by_contra! h
  apply hv
  rw [← totalResidue_at r c inj i j, he]
  simp [totalResidue, h]

/-- Clearing one denominator isolates the sum of all residues at that rate. -/
theorem totalResidueLimit (rate : I → ℝ) (c : I → J → ℝ) (p : ℝ) (j : J) :
    Tendsto (fun s => (s + p) * spectrum rate c s j)
      (𝓝[≠] (-p)) (𝓝 (totalResidue rate c p j)) := by
  have ht : Tendsto (fun s : ℝ => s) (𝓝[≠] (-p)) (𝓝 (-p)) :=
    tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
  have hl : ∀ k, Tendsto (fun s => (s + p) * (c k j / (s + rate k)))
      (𝓝[≠] (-p)) (𝓝 (if rate k = p then c k j else 0)) := by
    intro k
    split
    · next h =>
      rw [h]
      apply tendsto_const_nhds.congr'
      filter_upwards [self_mem_nhdsWithin] with s hs
      have hne : s + p ≠ 0 := by
        exact fun he => hs (eq_neg_of_add_eq_zero_left he)
      field_simp
    · next h =>
      have hne : -p + rate k ≠ 0 := by
        intro he
        exact h (by linarith)
      simpa using (ht.add_const p).mul
        (tendsto_const_nhds (x := c k j) |>.div (ht.add_const (rate k)) hne)
  simpa [spectrum, Finset.mul_sum, totalResidue] using tendsto_finsetSum Finset.univ (fun k _ => hl k)

theorem totalResidue_eq {r : I → ℝ} {q : K → ℝ} {c : I → J → ℝ} {d : K → J → ℝ}
    (he : spectrum r c = spectrum q d) : totalResidue r c = totalResidue q d := by
  funext p j
  have hl := totalResidueLimit r c p j
  rw [he] at hl
  exact tendsto_nhds_unique hl (totalResidueLimit q d p j)

/-- Removing a single denominator and approaching its pole isolates its residue. -/
theorem residueLimit (rate : I → ℝ) (hinj : Function.Injective rate)
    (c : I → J → ℝ) (i : I) (j : J) :
    Tendsto (fun s => (s + rate i) * spectrum rate c s j)
      (𝓝[≠] (-rate i)) (𝓝 (c i j)) := by
  rw [← totalResidue_at rate c hinj i j]
  exact totalResidueLimit rate c (rate i) j

theorem uniqueResidues (rate : I → ℝ) (hinj : Function.Injective rate)
    (c d : I → J → ℝ) (he : spectrum rate c = spectrum rate d) : c = d := by
  exact residues_ext hinj (totalResidue_eq he)

variable (rate : I → ℝ)

/-- A nonzero residue cannot disappear in another simple-pole representation. -/
theorem visibleRate {K : Type} [Fintype K] (r : K → ℝ)
    (inj : Function.Injective rate) (c : I → J → ℝ) (d : K → J → ℝ)
    (he : spectrum rate c = spectrum r d) (i : I) (j : J) (hv : c i j ≠ 0) :
    ∃ k, r k = rate i := by
  exact rate_mem_of_residues inj (totalResidue_eq he) i j hv

end MemDyn
