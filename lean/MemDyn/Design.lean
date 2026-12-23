module

public import MemDyn.Core.Weights

@[expose] public section

/-! # Appendix H.4. Timing observations under correlated noise

The first observation has index zero in the recursion. A state (k,j)
means k+1 observations with final grid index j. Infeasible states j < k
are intentionally excluded from maximization.
-/
open Set
noncomputable section
namespace MemDyn.Design

def innovation {E : Type*} [NormedAddCommGroup E] [SMul ℝ E]
    (σ ρ : ℝ) (d : ℕ → E) (i j : ℕ) : ℝ :=
  ‖d j - ρ^(j-i) • d i‖^2 / (σ^2 * (1-ρ^(2*(j-i))))

variable (first : ℕ → ℝ) (cost : ℕ → ℕ → ℝ)

/-- Scores of all increasing schedules ending at j. The transition cost
can be any fixed weighted sum of innovation costs. -/
def scores : ℕ → ℕ → Set ℝ
  | 0, j => {first j}
  | k+1, j => {x | ∃ i < j, ∃ y ∈ scores k i, x = y + cost i j}

theorem feasible {k j : ℕ} {x : ℝ} (h : x ∈ scores first cost k j) : k ≤ j := by
  induction k generalizing j x with
  | zero => exact Nat.zero_le _
  | succ k ih =>
    obtain ⟨i, hij, y, hy, _⟩ := h
    exact Nat.succ_le_of_lt (lt_of_le_of_lt (ih hy) hij)

/-- A table satisfying the Bellman recurrence gives an attainable optimum,
including the first observation and grids with only one feasible predecessor. -/
theorem bellman (V : ℕ → ℕ → ℝ) (init : ∀ j, V 0 j = first j)
    (step : ∀ k j, k < j →
      IsGreatest {x | ∃ i, k ≤ i ∧ i < j ∧ x = V k i + cost i j} (V (k+1) j))
    {k j : ℕ} (hk : k ≤ j) : IsGreatest (scores first cost k j) (V k j) := by
  induction k generalizing j with
  | zero => rw [init, scores]; exact isGreatest_singleton
  | succ k ih =>
    obtain ⟨⟨i, hi, hij, he⟩, ub⟩ := step k j hk
    constructor
    · exact ⟨i, hij, V k i, (ih hi).1, he⟩
    · rintro x ⟨l, hlj, y, hy, rfl⟩
      have hl := feasible first cost hy
      exact (add_le_add ((ih hl).2 hy) (le_refl (cost l j))).trans (ub ⟨l, hl, hlj, rfl⟩)

/-- The bound applies to each feasible design, hence also to a maximizer
of the worst-case distance, if one exists. -/
theorem worstBound {I : Type} [Fintype I] (w d : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (total : ∑ i, w i = 1) (lower optimum : ℝ) (hd : ∀ i, lower ≤ d i)
    (upper : ∑ i, w i * d i ≤ optimum) : lower ≤ optimum := by
  let weights : Weights I := ⟨w, hw, total⟩
  calc
    lower = ∑ i, w i * lower := (weights.sum_const lower).symm
    _ ≤ ∑ i, w i * d i := weights.sum_le_sum (f := fun _ => lower) (g := d) fun i _ => hd i
    _ ≤ optimum := upper

end MemDyn.Design
