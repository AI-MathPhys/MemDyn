module

public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Tactic.Ring

@[expose] public section

/-! # A four-condition contrast

Static clamp levels and entire input histories can both index the two
sources. Terms depending on only one source cancel at any baseline.
-/
namespace MemDyn

section Pair
variable {A B : Type} (f : A → ℝ) (g : B → ℝ) (u : A → ℝ) (v : B → ℝ)
    (c γ : ℝ)

/-- The functions f and g absorb all effects involving only one varied history. -/
def production (x : A) (y : B) := f x + g y + c + γ * u x * v y

def contrast (p : A → B → ℝ) (x x₀ : A) (y y₀ : B) :=
  p x y - p x y₀ - p x₀ y + p x₀ y₀

theorem mixedProduction (x x₀ : A) (y y₀ : B) :
    contrast (production f g u v c γ) x x₀ y y₀ =
      γ * (u x - u x₀) * (v y - v y₀) := by
  unfold contrast production
  ring

/-- Apply the contrast after subtracting an intercept and scaling the response. -/
theorem contrast_affine (p : A → B → ℝ) (δ offset : ℝ) (x x₀ : A) (y y₀ : B) :
    contrast (fun i k => δ * (p i k - offset)) x x₀ y y₀ =
      δ * contrast p x x₀ y y₀ := by
  unfold contrast
  ring

end Pair
end MemDyn
