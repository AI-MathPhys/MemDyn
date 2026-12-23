# MemDyn in Lean 4

[Paper](../manuscript/MemDyn_manuscript.pdf) · [LaTeX source](../manuscript/main.tex) · [All modules](MemDyn.lean) · [Axiom audit](Audit.lean) · [Numerical experiments](../REPRODUCIBILITY.md)

What can a perturbation tell us about a network? The proofs here follow the paper from the steady-state gain of one memory channel to the identification of interactions, the limits of prediction after a reset, and the probability of recovering a pair of sources. Each numbered theorem, proposition and corollary has a corresponding formal development. The [scope notes](#where-the-proofs-start) specify which modeling steps enter as hypotheses.

## Build and check

Install [elan](https://github.com/leanprover/elan) and Git. From the repository root run

```sh
cd lean
lake exe cache get
lake build
lake env lean Audit.lean
```

The [toolchain](lean-toolchain) selects Lean 4.36.0. The [manifest](lake-manifest.json) pins mathlib and its dependencies. The first run downloads dependencies and precompiled mathlib files. Subsequent builds reuse the local cache. Python, JAX, datasets and a GPU are unnecessary.

`lake build` checks every module imported by [MemDyn.lean](MemDyn.lean). The separate audit prints the dependencies of key theorems and fails if any declaration in the `MemDyn` namespace depends on an axiom outside `propext`, `Classical.choice` and `Quot.sound`. This also catches `sorryAx`. An audit checks the proof dependencies. To evaluate how a theorem applies to an experiment, read its hypotheses.

## Try a proof

Open **this folder** in VS Code with the Lean 4 extension. After building, open [Example.lean](Example.lean) or check it from the terminal with `lake env lean Example.lean`.

```lean
import MemDyn

open MemDyn

-- Positive stage rates and zero derivatives force the output to equal the input.
example {a z h u v : ℝ} (hu : 0 < u) (hv : 0 < v)
    (hz : u * (a - z) = 0) (hh : v * (z - h) = 0) : h = a :=
  (unitGain hu hv hz hh).2

#check singleClamp
#check halfOrder
#print axioms Kernels.kernelDensity
```

Use **Go to Definition** on a name to jump to the proof. To work on one topic, run, for example, `lake build MemDyn.HalfTimes`. Imports also work individually, such as `import MemDyn.Channels`.

## Shared results

Use `import MemDyn` for the whole project. To build on one argument, import its module directly. The file paths group related proofs. The public names stay in their original namespaces.

| Module | What it proves once | Where it is used |
| --- | --- | --- |
| [Core.Contrast](MemDyn/Core/Contrast.lean) | A four-condition contrast cancels terms that depend on a single source. | `pairClamp` takes scalar levels as inputs. `mixedRank` and `partnerClamp` take entire histories. |
| [Core.Loss](MemDyn/Core/Loss.lean) | `lossReduction` expands the change in squared error after a correction. | Test MSE, the ridge objective and `Exchange.fittedMargin` for a rival template. |
| [Core.Weights](MemDyn/Core/Weights.lean) | Weighted inequalities need only hold at indices with positive weight. | Monotonicity and order of half-time curves, plus the worst-case bound in experimental design. |
| [Dynamics.Comparison](MemDyn/Dynamics/Comparison.lean) | One integrating factor gives a sign comparison, a two-sided barrier and a comparison for a single relaxation stage. | Both cascade stages, the target bound and the memory-reset integral. |
| [Dynamics.Step](MemDyn/Dynamics/Step.lean) | A normalized two-stage solution increases to one and respects stagewise rate order. | Weighted half-times, the post-shutoff slope and the constant-rate transfer calculation. |
| [Spectrum.Residues](MemDyn/Spectrum/Residues.lean) | `totalResidue` sums coefficients at each rate. Its value determines visibility and, for distinct rates, individual coefficients. | Equality of the full spectra and equality on positive frequencies supply the same input to the identification proofs. |

For example, follow `relaxationOrder` in [Comparison](MemDyn/Dynamics/Comparison.lean). [Step.faster](MemDyn/Dynamics/Step.lean) applies it twice. The first application compares the two first-stage outputs, which become the inputs to the second application. [progressOrder](MemDyn/HalfTimes.lean) then combines the channel comparisons with `Weights.sum_le_sum`. This last step is also available for other weighted observables.

## Paper to proof

Names below are relative to `MemDyn`. The labels in the first column are searchable in the [LaTeX source](../manuscript/main.tex).

| Paper result | Start here | What Lean checks |
| --- | --- | --- |
| Theorem 1 · `thm:main_arch` | [Identification](MemDyn/Identification.lean) and [Feedback](MemDyn/Feedback.lean) | `singleClamp` separates direct and delayed strength. `pairClamp` isolates the interaction by four measurements. `branchSlopes` differentiates the source and readout equations. `feedbackInversion` proves invertibility of the measured source changes and recovers the signed interaction matrix. |
| Proposition 1 · `prop:expressivity` | [Density](MemDyn/Density.lean), [Laplace](MemDyn/Laplace.lean) and [Responses](MemDyn/Responses.lean) | `Kernels.kernelDensity` proves density of the signed span in real L¹ on the positive half-line. [`mixedProduction`](MemDyn/Core/Contrast.lean) and `mixedRank` prove that a grid of mixed responses has rank at most one. |
| Proposition 2 · `prop:half_times` | [Step](MemDyn/Dynamics/Step.lean) and [HalfTimes](MemDyn/HalfTimes.lean) | `uniqueMidpoint` proves existence and uniqueness. `Step.complementary`, `equalRates`, `halfSign` and `halfOrder` give equality and both directions of the rate comparison. |
| Proposition 3 · `prop:nonmarkov` | [Responses](MemDyn/Responses.lean) | `resetLowerBound` holds in any normed additive group, including L². `imperfectReset` allows different forecasts. `splice` integrates the two target equations with a common direct drive. At equal initial states its first term vanishes. |
| Corollary 1 · `cor:mean_memory` | [Responses](MemDyn/Responses.lean) and [HalfTimes](MemDyn/HalfTimes.lean) | `partnerClamp` cancels the interaction and partner amplitude when the mixed plateau is nonzero. Use the arithmetic mean as `u` and uniform `Weights` for midpoint recovery. |
| Proposition 4 · `prop:channels` | [Transfer](MemDyn/Transfer.lean), [Channels](MemDyn/Channels.lean) and [Poles](MemDyn/Poles.lean) | `directLimit`, `residueFromPositive` and `visibleFromPositive` recover direct effects, residues and visible rates. `matchingFromPositive` characterizes compatible pairings. `recoverWeights` and `uniqueMatching` identify the remaining freedom. |
| Proposition 5 · `prop:projection` | [Responses](MemDyn/Responses.lean) | `projectedFeatures` proves the matrix orthogonality identity. `ridgeSplit` and `preservesObserved` give equality of observed minimizer sets for fixed latent coefficients. `improvesIff` is the strict test-MSE criterion. |
| Theorem 2 · `thm:swap` | [Exchange](MemDyn/Exchange.lean) | `Exchange.bayesIffNearest` and `Exchange.decision` give the decision geometry. `Exchange.signAccuracy` computes the probability for independent standard normal errors. `chanceZero`, `chanceAligned` and `accuracyLimit` give the boundary cases and limit in the same namespace. |

## Three proof paths

### Why one channel has unit gain

[Identification](MemDyn/Identification.lean) starts with two scalar equations. A positive rate times a gap can vanish only when the gap vanishes. At equilibrium this makes both states equal to the clamped activity. The proof of `singleClamp` then uses the onset slope and the equilibrium equation to isolate the sum of delayed coefficients. For feedback, follow `branchSlopes` to `feedbackInversion`. The matrix `P` has source rows and target columns, while `U` and `K` have target rows and source columns.

### Why a bank can approximate a linear kernel

The formal proof uses a weighted Hilbert space in place of the paper's direct L¹ duality argument. Choose an interior rate $p$ and weight time by $t e^{-pt}$. Nearby equal-rate kernels become scalar multiples of $e^{st}$ for $s$ close to zero.

1. [Laplace](MemDyn/Laplace.lean) proves that two finite measures with matching moment-generating functions near zero agree. Analytic continuation reaches the imaginary axis, where characteristic functions determine the measures.
2. For an orthogonal function $g$, the nonnegative densities $|g|+g$ and $|g|$ have equal transforms. Hence $g=0$ almost everywhere. This is `Kernels.expComplete`.
3. [Density](MemDyn/Density.lean) passes from L² to L¹ by Hölder's inequality and indicator functions, then removes the weight. The conclusion concerns arbitrary finite signed combinations. It gives no fixed width or bound on the coefficients.

### Why two different banks can fit one step

[Transfer](MemDyn/Transfer.lean) verifies the time-domain solution for distinct stage rates and integrates the production record in `bankTransfer`. [Channels](MemDyn/Channels.lean) represents an unordered pairing by a fixed-point-free involution. Each pair occurs twice in the sum, accounting for the factor of one half. [Poles](MemDyn/Poles.lean) clears a common denominator on positive frequencies and evaluates the analytic identity at each pole. Read `pairingAmbiguity` and `meanDistinguishes` together for the four-rate example where a second measurement distinguishes two single-source fits.

## Where the proofs start

- **Trajectories.** [Bounds](MemDyn/Bounds.lean) proves `cascadeBounds`, `targetBound` and the positive post-shutoff slope along supplied solutions. [`Step`](MemDyn/Dynamics/Step.lean) uses normalized progress from zero to one in both directions, so physical washout is $\alpha(1-v)$ and loading is $\alpha v$. Rates have primitives and a positive lower bound. Derivatives at time zero use a differentiable extension of each phase. Global ODE existence, uniqueness and the complete piecewise-input construction are outside this development.
- **Measurements and feedback.** Clamp proofs take the stated slope and plateau equations as inputs. `branchSlopes` assumes differentiable equilibrium curves through rest. The implicit-function construction and convergence to that branch are separate analytical questions. `hessianCorrection` takes the second-order chain rule identity as input.
- **Transfers.** The measured signal is the production drive, with step height known and nonzero. Matching uses distinct positive rates on the recovered pole set. The exclusion of arbitrary rival banks with repeated poles at fixed width is outside the formalization.
- **Regression and probability.** The projection proof starts from symmetry and reproduction of the observed columns. Use the same tie-breaking convention for a nonunique fit. The exchange calculation starts after whitening and projection, under one oriented assignment. It assumes independent Gaussian coordinates with the stated means. The whitening construction and the symmetry reduction over assignments are separate from the integration. `Exchange.rivalBound` needs the projected Gaussian laws and the implication from a wrong choice to a margin crossing.
- **Other appendix results.** [Readout](MemDyn/Readout.lean) covers the collinear ridge limit and diagonal removal. [Bounds](MemDyn/Bounds.lean) checks the intrinsic-clock formula and duplicate-channel example. [Design](MemDyn/Design.lean) defines the innovation cost and proves optimality of an attainable Bellman recurrence for the weighted objective and its worst-case upper bound. It assumes the innovation formula. The empirical choice of sample times has no certified global optimum here.

This is a formal companion to the mathematical results. It does not certify the Python implementation, fitted parameters, simulations or reported statistics. For those, see the [reproduction guide](../REPRODUCIBILITY.md).
