import MemDyn

open MemDyn

-- Positive stage rates and zero derivatives force the output to equal the input.
example {a z h u v : ℝ} (hu : 0 < u) (hv : 0 < v)
    (hz : u * (a - z) = 0) (hh : v * (z - h) = 0) : h = a :=
  (unitGain hu hv hz hh).2

#check singleClamp
#check halfOrder
#print axioms Kernels.kernelDensity
