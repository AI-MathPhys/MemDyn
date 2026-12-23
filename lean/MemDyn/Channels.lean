module

public import MemDyn.Spectrum.Residues
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.NormNum

@[expose] public section

/-! # Appendix A.10. Transfers, vector residues and pole matching. -/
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

omit [Fintype I] in
theorem recoverResidues (pos : ∀ i, 0 < rate i) (inj : Function.Injective rate)
    (c : I → J → ℝ) : residues rate P (reconstruct rate P c) = c := by
  calc
    _ = reconstruct rate P (residues rate P c) := by
      funext i j
      unfold residues reconstruct
      rw [mul_left_comm]
    _ = c := recoverWeights rate P pos inj c

omit [Fintype I] in
theorem oppositeResidues (B : I → J → ℝ) (hB : ∀ i, B (P.mate i) = B i) (i : I) :
    residues rate P B (P.mate i) = -residues rate P B i := by
  funext j
  simp only [residues, P.invol i, hB i, Pi.neg_apply]
  rw [← neg_sub (rate (P.mate i)) (rate i), div_neg, neg_mul, mul_comm (rate i)]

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
  simp only [f, oppositeResidues rate P B hB i, Pi.neg_apply]
  unfold residues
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
    exact oppositeResidues rate P B hB
  · intro hc
    refine ⟨reconstruct rate P c, ?_, ?_⟩
    · intro i
      funext j
      simp only [reconstruct, P.invol i, hc i, Pi.neg_apply]
      rw [← neg_sub (rate (P.mate i)) (rate i), neg_div, neg_mul_neg, mul_comm (rate i)]
    · rw [recoverResidues rate P pos inj]

omit [Fintype I] in
theorem uniqueMatching (c : I → J → ℝ) (Q : Pairing I)
    (unique : ∀ i, ∃! k, c k = -c i)
    (hP : ∀ i, c (P.mate i) = -c i) (hQ : ∀ i, c (Q.mate i) = -c i) :
    P.mate = Q.mate := by
  funext i
  exact (unique i).unique (hP i) (hQ i)

end Spectrum
end MemDyn
