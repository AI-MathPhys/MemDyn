# Reproducibility Guide & Artifact-to-Paper Map

This document maps every theoretical result (**Theorem 1, Proposition 1, Theorem 2**), main and supplementary figure, and LaTeX benchmark table in *MemDyn: Learning Interacting Dynamical Systems with Source-Isolated Adaptive Memory* (`manuscript/MemDyn_manuscript.pdf`) to its script in `experiments/` and its SHA-256-locked archive in `results/`.

> **Schema note:** The immutable SHA-256-locked archive files under `results/` preserve the original internal JSON key identifiers (`memgrn`, `cl_memgrn`, `memgrn_ortho`) from prior to the manuscript rename to **MemDyn** so every original checksum verifies bit-for-bit without alteration. In the `memdyn` Python package, canonical enum members are `DynamicalModelFamily.MEMDYN` and `ClosedLoopModelFamily.MEMDYN` (with backward-compatible aliases for legacy strings).

---

## Quick Verification (<5 s, No Raw Downloads Required)

```bash
python -m experiments.run_suite --group reproduce   # 22 design locks + 19 claim-ledger files + RK4 replays
python -m experiments.run_suite --group verify      # deterministic proof suite -> results/theory_verification.json
python -m experiments.run_suite --group figures     # rebuild 19 LaTeX tables (output/tables/) & diagnostic panels
pytest -q                                           # full unit, API, gradient-flow & reproducibility test suite
```

---

## 1. Theoretical Verification (`experiments/verify_theory.py`)

| Result | Statement | Verification Module Function (`memdyn.theory` / `identification`) | Output Archive |
| :--- | :--- | :--- | :--- |
| **Thm. 1(i)** | Source separation vs. coupled-gate & Mamba/S6 $\Delta(a)$ cross-talk | `verify_coupled_crosstalk_theorem`, `verify_general_s_covariance_crosstalk_theorem`, `verify_selective_ssm_crosstalk_corollary` | `results/theory_verification.json` |
| **Thm. 1(ii)** | Closed-loop absorbing ball & clamp identifiability vs. $GL(M)$ gauge | `verify_closed_loop_stability_and_identifiability_theorem` | `results/theory_verification.json` |
| **Thm. 1(iii)** | Unit steady-state gain & delayed post-shutoff peaking vs. 1st-order LTC | `verify_unit_dc_gain_and_second_order_vs_local_ltc` | `results/theory_verification.json` |
| **Prop. 1(i)** | State-only ODE iso-state $L^2$ error floor | `verify_iso_expression_proposition` | `results/theory_verification.json` |
| **Prop. 1(ii)** | Exact additive carryover + delayed-production splice accounting | `memory_reset_splice_decomposition`, `compute_exact_contributions` | `results/theory_verification.json` |
| **Prop. 1(iii)** | Fixed-feature orthogonal cofactor decoupling & oracle OOD risk reduction | `verify_orthogonal_cofactor_invariance_proposition`, `verify_ortho_ood_generalization_theorem` | `results/theory_verification.json` |
| **Thm. 2** | Exact unordered-pair recovery under symmetric cancellation & AR(1) DP | `exact_swap_cancellation_accuracy`, `ar1_innovation_schedule_bound`, `paired_schedule_certificate` | `results/theory_verification.json` |

---

## 2. Manuscript Figures (`figures/`)

| Manuscript Figure | File(s) in `figures/` | Primary Source Archive(s) |
| :--- | :--- | :--- |
| **Overview Graphic** | `MemDyn_overview.png` | Conceptual summary schematic |
| **Figure 1** | `MemDyn_Figure1_architecture.{pdf,png}` | Architecture & pulse-response schematic |
| **Figure 2** | `MemDyn_Figure2_summary.png`, `MemDyn_Figure2_experimental_summary.pdf` | Synthesizes `fair_open_loop`, `fair_closed_loop`, `cross_domain_portraits`, `cyclic_double_ko` |
| **Fig. S1** | `fig3_multitf_ltc_ortho.{pdf,png}` | `fair_open_loop/scores.json`, `cyclic_double_ko/scores.json` |
| **Fig. S2** | `fig6_trajectories_and_kinetics.{pdf,png}` | `trajectory_examples.npz`, `cross_domain_portraits/scores.json` |
| **Fig. S3** | `fig2_cross_domain_networks.{pdf,png}` | `fair_open_loop/scores.json`, `fair_closed_loop/scores.json` |
| **Fig. S4** | `fig2_human_longitudinal.{pdf,png}` | `hipsc_closed_loop/scores.json`, `fair_closed_loop/scores.json`, `fair_open_loop/scores.json` |
| **Fig. S5** | `fig4_yeast_chromatin_portraits.{pdf,png}` | `fair_open_loop/scores.json`, `msn2_joint_and_cross_readout/scores.json`, `cross_domain_portraits/scores.json` |
| **Fig. S6** | `fig7_cross_domain_hysteresis.{pdf,png}` | `cross_domain_portraits/scores.json` |
| **Fig. S7** | `fig5_mammalian_and_scaling.{pdf,png}` | `macrophage_multitf/scores.json`, `fair_open_loop/scores.json` |

---

## 3. Benchmark Scripts → Archived JSONs (`results/`)

| Group | Script (`experiments/...`) | Output Directory (`results/...`) | Raw Data Required? |
| :--- | :--- | :--- | :--- |
| `core` | `run_fair_open_loop_suite.py` | `fair_open_loop/` | `beijing_aq`, `emt_gse147405`, `financial_defi`, `msn2` |
| `core` | `run_fair_closed_loop_suite.py` | `fair_closed_loop/` | `metr_la`, `reddit_temporal`, `marson_cd4t` (IEEE-39 is synthetic) |
| `core` | `run_cross_domain_portraits.py` | `cross_domain_portraits/` | `beijing_aq`, `financial_defi`, `metr_la`, `msn2` |
| `controlled` | `run_cyclic_double_ko.py` | `cyclic_double_ko/` | No (synthetic 12-world generator) |
| `controlled` | `run_sensitivity_ablations.py` | `sensitivity_ablations/` | No (synthetic) |
| `controlled` | `export_trajectory_examples.py` | `trajectory_examples.npz` | No (synthetic) |
| `biology` | `run_hipsc_closed_loop.py` | `hipsc_closed_loop/` | `hipsc_perturbseq` |
| `biology` | `run_msn2_joint_and_transfer.py` | `msn2_joint_and_cross_readout/` | `msn2` |
| `biology` | `run_macrophage_multitf.py` | `macrophage_multitf/` | `macrophage` |
| `biology` | `run_nfkb_ortho.py` | `nfkb_ortho/` | `nfkb` |
| `legacy` | `legacy/run_*.py` (13 scripts) | Corresponding standalone dirs | Optional (superseded by `core` fair suites) |
