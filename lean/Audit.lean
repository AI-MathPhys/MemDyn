import MemDyn
import Lean.Util.CollectAxioms

/-! Run after building with `lake env lean Audit.lean`. -/
open Lean

-- Inspect shared results as well as their applications.
#print axioms MemDyn.absBarrier
#print axioms MemDyn.relaxationOrder
#print axioms MemDyn.Weights.sum_le_sum
#print axioms MemDyn.totalResidueLimit
#print axioms MemDyn.lossReduction
#print axioms MemDyn.mixedProduction

#print axioms MemDyn.branchSlopes
#print axioms MemDyn.Kernels.kernelDensity
#print axioms MemDyn.mixedRank
#print axioms MemDyn.uniqueMidpoint
#print axioms MemDyn.halfOrder
#print axioms MemDyn.splice
#print axioms MemDyn.partnerClamp
#print axioms MemDyn.bankTransfer
#print axioms MemDyn.matchingFromPositive
#print axioms MemDyn.preservesObserved
#print axioms MemDyn.Exchange.signAccuracy

-- Check transitive dependencies, including private lemmas used by public declarations.
run_cmd do
  let allowed := [`propext, `Classical.choice, `Quot.sound]
  let env ← getEnv
  let mut count : Nat := 0
  for (name, _) in env.constants do
    if !(`MemDyn).isPrefixOf name then continue
    count := count + 1
    for ax in ← collectAxioms name do
      unless allowed.contains ax do
        throwError "{name} depends on unexpected axiom {ax}"
  if count == 0 then throwError "No MemDyn declarations found"
  logInfo m!"Checked {count} declarations in the MemDyn namespace."
