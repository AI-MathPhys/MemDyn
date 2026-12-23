module

public import MemDyn.Identification
public import Mathlib.Analysis.Calculus.Deriv.MeanValue

@[expose] public section

/-! # Appendix A.10. Transfers, vector residues and pole matching. -/
open Filter Topology
noncomputable section
namespace MemDyn

def transfer (p q s : ℝ) := p * q / ((s + p) * (s + q))

theorem stageExchange (p q s : ℝ) : transfer p q s = transfer q p s := by
  unfold transfer
  rw [mul_comm p q, mul_comm (s + p)]

theorem partialFractions {p q s : ℝ} (b : ℝ)
    (hpq : p ≠ q) (hp : s + p ≠ 0) (hq : s + q ≠ 0) :
    b * transfer p q s =
      p * q / (q - p) * b * (1 / (s + p) - 1 / (s + q)) := by
  have hd := sub_ne_zero.mpr hpq.symm
  unfold transfer
  field_simp
  ring

theorem pairingAmbiguity {s : ℝ} (hs : 0 ≤ s) :
    2 / 3 * transfer 1 3 s + 1 / 4 * transfer 2 4 s =
    3 / 4 * transfer 1 4 s + 1 / 6 * transfer 2 3 s := by
  unfold transfer
  field_simp
  ring

theorem meanDistinguishes :
    (transfer 1 3 1 + transfer 2 4 1) / 2 ≠ (transfer 1 4 1 + transfer 2 3 1) / 2 := by
  norm_num [transfer]

theorem recoverPartner {p q R ρ : ℝ} (hp : 0 < p) (hq : p < q) (hR : 0 < R)
    (h : ρ = p * q / (R * (q - p))) : q = R * ρ * p / (R * ρ - p) := by
  have hd : 0 < q - p := sub_pos.mpr hq
  have eq : R * ρ - p = p ^ 2 / (q - p) := by
    rw [h]
    field_simp
    ring
  rw [eq, h]
  field_simp

section Spectrum
variable {I J : Type} [Fintype I]

/-- Each index labels one pole, not one channel. Columns are observed targets. -/
def spectrum (rate : I → ℝ) (c : I → J → ℝ) (s : ℝ) (j : J) :=
  ∑ i, c i j / (s + rate i)

/-- Removing a single denominator and approaching its pole isolates its residue. -/
theorem residueLimit (rate : I → ℝ) (hinj : Function.Injective rate)
    (c : I → J → ℝ) (i : I) (j : J) :
    Tendsto (fun s => (s + rate i) * spectrum rate c s j)
      (𝓝[≠] (-rate i)) (𝓝 (c i j)) := by
  classical
  have ht : Tendsto (fun s : ℝ => s) (𝓝[≠] (-rate i)) (𝓝 (-rate i)) :=
    tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
  have hl : ∀ k, Tendsto (fun s => (s + rate i) * (c k j / (s + rate k)))
      (𝓝[≠] (-rate i)) (𝓝 (if k = i then c i j else 0)) := by
    intro k
    split
    · next h =>
      subst k
      apply tendsto_const_nhds.congr'
      filter_upwards [self_mem_nhdsWithin] with s hs
      have hne : s + rate i ≠ 0 := by
        exact fun he => hs (eq_neg_of_add_eq_zero_left he)
      field_simp
    · next h =>
      have hne : -rate i + rate k ≠ 0 := by
        intro he
        exact h (hinj (by linarith))
      simpa using (ht.add_const (rate i)).mul
        (tendsto_const_nhds (x := c k j) |>.div (ht.add_const (rate k)) hne)
  simpa [spectrum, Finset.mul_sum] using tendsto_finsetSum Finset.univ (fun k _ => hl k)

theorem uniqueResidues (rate : I → ℝ) (hinj : Function.Injective rate)
    (c d : I → J → ℝ) (he : spectrum rate c = spectrum rate d) : c = d := by
  funext i j
  have hl := residueLimit rate hinj c i j
  rw [he] at hl
  exact tendsto_nhds_unique hl (residueLimit rate hinj d i j)

/-- A fixed-point-free involution enumerates unordered pairs without
choosing either a channel order or an order of stages. -/
structure Pairing (I : Type) where
  mate : I → I
  invol : Function.Involutive mate
  distinct : ∀ i, mate i ≠ i

variable (rate : I → ℝ) (P : Pairing I)

/-- A weight vector repeated at both ends of each pair. -/
def residues (B : I → J → ℝ) (i : I) (j : J) :=
  rate i * rate (P.mate i) / (rate (P.mate i) - rate i) * B i j

def reconstruct (c : I → J → ℝ) (i : I) (j : J) :=
  (rate (P.mate i) - rate i) / (rate i * rate (P.mate i)) * c i j

omit [Fintype I] in
theorem recoverWeights (pos : ∀ i, 0 < rate i) (inj : Function.Injective rate)
    (B : I → J → ℝ) : reconstruct rate P (residues rate P B) = B := by
  funext i j
  have hp := pos i
  have hq := pos (P.mate i)
  have hd := sub_ne_zero.mpr (inj.ne (P.distinct i))
  unfold reconstruct residues
  field_simp

/-- Regroup the terms of the simple-pole expansion into channel transfers.
Each unordered pair occurs twice in the sum on the right. -/
theorem pairedTransfer (inj : Function.Injective rate)
    (B : I → J → ℝ) (hB : ∀ i, B (P.mate i) = B i)
    (s : ℝ) (hs : ∀ i, s + rate i ≠ 0) (j : J) :
    spectrum rate (residues rate P B) s j =
      (∑ i, B i j * transfer (rate i) (rate (P.mate i)) s) / 2 := by
  let e : Equiv.Perm I := ⟨P.mate, P.mate, P.invol, P.invol⟩
  let f := fun i => residues rate P B i j / (s + rate i)
  change (∑ i, f i) = _
  rw [eq_div_iff (by norm_num : (2 : ℝ) ≠ 0), mul_two]
  conv_lhs => rhs; rw [← Equiv.sum_comp e f]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  change f i + f (P.mate i) = _
  rw [partialFractions _ (inj.ne (P.distinct i).symm) (hs i) (hs _)]
  simp only [f, residues, P.invol i, hB i]
  rw [← neg_sub (rate (P.mate i)) (rate i), div_neg, neg_mul, neg_div, mul_comm (rate i)]
  ring

/-- Proposition 4 on the recovered simple-pole spectrum. Equality of
transfer sums is tested after the common direct term has been removed. -/
theorem compatibleIff (pos : ∀ i, 0 < rate i) (inj : Function.Injective rate)
    (c : I → J → ℝ) :
    (∃ B, (∀ i, B (P.mate i) = B i) ∧
      spectrum rate (residues rate P B) = spectrum rate c) ↔
      ∀ i, c (P.mate i) = -c i := by
  constructor
  · rintro ⟨B, hB, he⟩
    rw [← uniqueResidues rate inj _ _ he]
    intro i
    funext j
    simp only [residues, P.invol i, hB i, Pi.neg_apply]
    rw [← neg_sub (rate (P.mate i)) (rate i), div_neg, neg_mul, mul_comm (rate i)]
  · intro hc
    refine ⟨reconstruct rate P c, ?_, ?_⟩
    · intro i
      funext j
      simp only [reconstruct, P.invol i, hc i, Pi.neg_apply]
      rw [← neg_sub (rate (P.mate i)) (rate i), neg_div, neg_mul_neg, mul_comm (rate i)]
    · suffices residues rate P (reconstruct rate P c) = c by rw [this]
      funext i j
      have hp := pos i
      have hq := pos (P.mate i)
      have hd := sub_ne_zero.mpr (inj.ne (P.distinct i))
      unfold reconstruct residues
      field_simp

omit [Fintype I] in
theorem uniqueMatching (c : I → J → ℝ) (Q : Pairing I)
    (unique : ∀ i, ∃! k, c k = -c i)
    (hP : ∀ i, c (P.mate i) = -c i) (hQ : ∀ i, c (Q.mate i) = -c i) :
    P.mate = Q.mate := by
  funext i
  exact (unique i).unique (hP i) (hQ i)

/-- A nonzero residue cannot disappear in another simple-pole representation. -/
theorem visibleRate {K : Type} [Fintype K] (r : K → ℝ)
    (inj : Function.Injective rate) (c : I → J → ℝ) (d : K → J → ℝ)
    (he : spectrum rate c = spectrum r d) (i : I) (j : J) (hv : c i j ≠ 0) :
    ∃ k, r k = rate i := by
  by_contra! h
  have hc : ContinuousAt (fun s => spectrum r d s j) (-rate i) := by
    unfold spectrum
    rw [ContinuousAt]
    apply tendsto_finsetSum
    intro k _
    exact tendsto_const_nhds.div (tendsto_id.add_const _)
      (show -rate i + r k ≠ 0 by intro H; exact h k (by linarith))
  have hl := residueLimit rate inj c i j
  rw [he] at hl
  have hz := (continuousAt_id.add (continuousAt_const (y := rate i))).mul hc
  apply hv
  convert tendsto_nhds_unique hl (hz.continuousWithinAt (s := { -rate i }ᶜ)) using 1
  simp

end Spectrum
end MemDyn
