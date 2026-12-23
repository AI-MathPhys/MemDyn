import MemDyn

open MemDyn

-- Positive stage rates and zero derivatives force the output to equal the input.
example {a z h u v : ℝ} (hu : 0 < u) (hv : 0 < v)
    (hz : u * (a - z) = 0) (hh : v * (z - h) = 0) : h = a :=
  (unitGain hu hv hz hh).2

#check singleClamp
#check halfOrder
#print axioms Kernels.kernelDensity

-- A bound on each active channel is also a bound on the weighted output.
example {I : Type} [Fintype I] (w : Weights I) (x : I → ℝ) (b : ℝ)
    (h : ∀ i, 0 < w.w i → x i ≤ b) : ∑ i, w.w i * x i ≤ b :=
  (w.sum_le_sum (f := x) (g := fun _ => b) h).trans_eq (w.sum_const b)

-- Two opposite contributions at the same rate cancel before matching.
example (p c : ℝ) :
    totalResidue (fun _ : Bool => p) (fun i (_ : Unit) => if i then c else -c) p () = 0 := by
  simp [totalResidue]
