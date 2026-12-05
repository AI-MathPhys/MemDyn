# MemDyn: Memory-Augmented Dynamics (`memdyn`)

[![PyPI](https://img.shields.io/pypi/v/memdyn.svg)](https://pypi.org/project/memdyn/)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24874726.svg)](https://doi.org/10.5281/zenodo.24874726)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/AI-MathPhys/MemDyn/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/AI-MathPhys/MemDyn/blob/main/pyproject.toml)
[![JAX](https://img.shields.io/badge/backend-JAX-orange.svg)](https://github.com/AI-MathPhys/MemDyn/blob/main/pyproject.toml)
[![Manuscript](https://img.shields.io/badge/Manuscript-PDF-red.svg)](https://github.com/AI-MathPhys/MemDyn/blob/main/manuscript/MemDyn_manuscript.pdf)

Pure-Python library (`memdyn`) built on **JAX**, **NumPy**, and **SciPy** for learning interpretable, continuous-time interacting dynamical systems with **source-isolated, unit-DC-gain adaptive memory**. Includes the complete experimental suite (`experiments/`), checksum-verified dataset collector (`experiments/fetch_data.py`), 22 SHA-256-locked result archives (`results/`), publication figures (`figures/`), and LaTeX benchmark tables (`output/tables/`) accompanying:

> **MemDyn: Learning Interacting Dynamical Systems with Source-Isolated Adaptive Memory**  
> Aurélien Pélissier · [Manuscript PDF (40 pp.)](https://github.com/AI-MathPhys/MemDyn/blob/main/manuscript/MemDyn_manuscript.pdf) · [Zenodo Archive (`10.5281/zenodo.24874726`)](https://doi.org/10.5281/zenodo.24874726) · [Reproducibility Map](https://github.com/AI-MathPhys/MemDyn/blob/main/REPRODUCIBILITY.md) · [Dataset Licenses](https://github.com/AI-MathPhys/MemDyn/blob/main/DATA_LICENSES.md)

<p align="center">
  <img src="https://raw.githubusercontent.com/AI-MathPhys/MemDyn/main/figures/MemDyn_overview.png" width="95%" alt="MemDyn: Modeling History-Dependent Network Dynamics"/>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/AI-MathPhys/MemDyn/main/figures/MemDyn_Figure1_architecture.png" width="95%" alt="Figure 1: MemDyn structural separation of adaptive memory and network interactions"/>
</p>

*Figure 1 — **MemDyn** separates source-local adaptive temporal memory from explicit network interactions (**a**). Each source evolves private, normalized two-stage memory channels $(z_{ir}, h_{ir})$ governed by bounded neural rate functions $(\lambda^{(1)}_{ir}, \lambda^{(2)}_{ir})(a_i, z_{ir}, h_{ir})$ (**b**), feeding signed direct ($D_{ij}$), delayed ($B_{irj}$), and diagonal-free sparse pairwise ($\Gamma_{ikj}$) interaction weights—yielding conditional source isolation, unit steady-state gain, intervention-based clamp identification, and global boundedness (**c**). All main and supplementary figures are included in [`figures/`](https://github.com/AI-MathPhys/MemDyn/tree/main/figures).*

---

## What `memdyn` Provides

For a network of $S$ source drives $g_i(t)$ (bounded via $a_i = \tanh(g_i)$) influencing $N$ observed target states $y_j(t)$, **MemDyn** isolates nonlinear loading and recovery kinetics inside private two-stage channels ($r = 1, \dots, R$):

$$
\dot{z}_{ir} = \lambda^{(1)}_{ir}(a_i, z_{ir}, h_{ir})(a_i - z_{ir}), \qquad
\dot{h}_{ir} = \lambda^{(2)}_{ir}(a_i, z_{ir}, h_{ir})(z_{ir} - h_{ir})
$$

while confining cross-source integration to explicit interaction weights:

$$
\dot{y}_j = \sum_{i=1}^{S} D_{ij} a_i + \sum_{i=1}^{S}\sum_{r=1}^{R} B_{irj} h_{ir} + \sum_{1 \le i < k \le S} \Gamma_{ikj} \bar{h}_i \bar{h}_k - \delta_j y_j.
$$

Key capabilities in `src/memdyn/`:

- **Driven open-loop dynamics (`MemDynModel`):** Source-isolated adaptive two-stage memory with symmetric-base plus stage-asymmetry residual rate laws, optional diagonal-free low-rank pairwise cooperativity $\Gamma$, low-rank delayed readouts $O((S+N)K_m)$, and counterfactual source attribution $\Delta_{i \to j}(t) = y(u) - y(u_{-i})$.
- **Autonomous closed-loop networks (`ClosedLoopMemDyn`):** Recurrent feedback $g_i(t) = (1 - \mathrm{ko}_i)\gamma_i y_i(t) - \mathrm{ko}_i \gamma_i y_{i,\mathrm{basal}} + u_i(t)$ supporting zero-shot combinatorial interventions, warm-start teacher-forced clamping (`clamp_steps`), optional diagonal self-memory (`self_memory=True`), strict $O(B(SR+N)K_r)$ rank-factorized hollow readouts, and directed interaction discovery.
- **Partial observability (`MemDynOrtho`):** Two-stage residual orthogonalization that freezes the learned observed-source branch (**exact `0.0%` Stage-1 drift**) and appends an $L^2(\mathbb{P}_{\mathrm{train}})$-orthogonalized latent neural ODE with validation-selected shrinkage $\beta \in [0, 1]$.
- **Gauge-invariant hysteresis portraits (`compute_hysteresis_portrait`):** Simulated RK4 step-on / step-off half-times $(\tau_{1/2}^{\mathrm{on}}, \tau_{1/2}^{\mathrm{off}})$ and asymmetry ratio $\mathcal{H}_i = \tau_{1/2}^{\mathrm{off}} / \tau_{1/2}^{\mathrm{on}}$ (identically `1.000` for any linear constant-rate two-stage cascade, even when $\lambda^{(1)} \neq \lambda^{(2)}$).
- **Linear $O(SR)$ memory scaling:** At fixed channel count $R$, private memory parameters grow strictly linearly in $S$ (`15.4k` memory / `1.18M` total params at $S=512, N=2{,}048$ vs. `808k` / `5.01M` for Coupled Adaptive).
- **Matched baseline suites (`baselines.py`, `discrete_baselines.py`):** 16 continuous-time open-loop families, 10 closed-loop families (including `Depthwise SSM`, `Mamba` / selective SSM, `Source-Local LTC`, `Coupled LTC`, `CfC`, `Neural CDE`, `PerturbODE`, `Latent ODE`, `MEMDYN_UNPROJ`), plus pure-JAX `DLinear`, `GRU`, and causal `Temporal Transformer` baselines.
- **Theory & intervention design (`theory.py`, `identification.py`):** Deterministic audits of Theorem 1(i)–(iii), Proposition 1(i)–(iii), and Theorem 2 counterbalanced $4{:}1$ strength-swap identifiability with $\mathrm{AR}(1)$ innovation dynamic programming.

---

## Installation

Requires **Python 3.11+**. Core runtime dependencies are **`jax>=0.4.25`**, **`numpy>=1.26`**, and **`scipy>=1.12`**. The published wheel contains **only** `src/memdyn/` (experiment scripts, result archives, figures, and manuscript PDF remain outside the wheel).

```bash
# Install the library from PyPI
pip install memdyn

# Or install the latest commit from GitHub
pip install "git+https://github.com/AI-MathPhys/MemDyn.git"
```

Optional extras:

```bash
pip install "memdyn[experiments]"  # matplotlib, pandas, pyarrow, requests, scikit-learn, anndata
pip install "memdyn[dev]"          # pytest, ruff, build, twine
pip install "memdyn[all]"          # all optional dependencies
```

### Local Clone for Development & Paper Reproduction

```bash
git clone https://github.com/AI-MathPhys/MemDyn.git
cd MemDyn
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[all]"

# Check installed versions and run the fast (<2 s) numerical self-test
memdyn-info --check
```

---

## Quickstart

### 1. Open-Loop Driven Network, Attribution & Hysteresis Portrait (`MemDynModel`)

```python
import numpy as np
from memdyn import MemDynModel

# Inputs u: (batch, n_times, n_sources), targets y: (batch, n_times, n_targets)
model = MemDynModel(n_channels=3, hidden_width=4, cooperativity=True)
model.fit(
    train_u, train_y,
    dt=0.25,
    substeps=4,
    val_data=(val_u, val_y),
    seeds=(101, 202),
    reg_grid=(1e-4, 1e-3, 1e-2),
    total_updates=400,
)

y_hat = model.predict(test_u, y0=test_y[:, 0, :])         # (B, T, N)
effects = model.attribute(test_u, y0=test_y[:, 0, :])     # (S, B, T, N) counterfactual Delta_{i->j}(t)
weights = model.interaction_weights()                     # signed direct D, delayed B, total D + sum_r B
portrait = model.hysteresis_portrait(time_unit_scale=1.0) # tau_on, tau_off, H = tau_off / tau_on
print("Hysteresis ratios H:", np.round(portrait.hysteresis_ratio, 3))
```

### 2. Autonomous Closed-Loop Network & Zero-Shot Combinatorial Knockouts (`ClosedLoopMemDyn`)

```python
from memdyn import ClosedLoopMemDyn

# Train on wild-type + single-node knockouts (B, T, N) with ko_mask in [0, 1]^(B, N)
cl = ClosedLoopMemDyn(n_channels=3, hollow=True, self_memory=False, cooperativity=False)
cl.fit(train_y, dt=0.25, substeps=2, ko_mask=train_ko, basal_levels=basal, total_updates=400)

# Zero-shot rollout on unseen double knockouts (no future node traces supplied)
pred_double_ko = cl.predict(test_double_ko)
causal_graph = cl.interaction_matrix  # (N, N) directed counterfactual sensitivity matrix
```

### 3. Partial Observability with Frozen Stage-1 Attribution (`MemDynOrtho`)

```python
from memdyn import MemDynOrtho

ortho = MemDynOrtho(base_kwargs={"n_channels": 3, "hidden_width": 5}, latent_dim=12)
ortho.fit(train_u_obs, train_y, dt=0.25, val_data=(val_u_obs, val_y), total_updates=400)

y_total = ortho.predict(test_u_obs, y0=test_y[:, 0, :])          # y_obs + beta * y_lat_perp
y_stage1 = ortho.predict_observed(test_u_obs, y0=test_y[:, 0, :])# exact 0.0% Stage-1 drift
attr_full = ortho.attribute(test_u_obs, observed_only=False)
```

Runnable scripts in [`examples/`](https://github.com/AI-MathPhys/MemDyn/tree/main/examples):
- [`quickstart_open_loop.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/examples/quickstart_open_loop.py) — Driven `MemDynModel` fitting, counterfactual attribution, and gauge-invariant hysteresis ratios.
- [`quickstart_closed_loop.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/examples/quickstart_closed_loop.py) — Cyclic `ClosedLoopMemDyn` trained on single KOs and evaluated zero-shot on double KOs.
- [`quickstart_memdyn_ortho.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/examples/quickstart_memdyn_ortho.py) — Partially observed `MemDynOrtho` demonstrating exact `0.0%` Stage-1 drift.

---

## Library Modules (`src/memdyn/`)

| Module | Scope | Key Public Exports |
| :--- | :--- | :--- |
| [`api.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/api.py) | High-level ergonomic API | `MemDynModel`, `ClosedLoopMemDyn`, `MemDynOrtho` (with `.fit`, `.predict`, `.score`, `.save`/`.load`), `HysteresisPortrait`, `compute_hysteresis_portrait`, `build_stage_grid` |
| [`dynamics.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/dynamics.py) | Reference NumPy RK4 & midpoint ODEs | `MemDynConfig`, `MemDynParams`, `RateInputMode`, `rollout_memdyn_rk4`, `rollout_closed_loop_memdyn_rk4`, `compute_exact_contributions`, `memory_reset_splice_decomposition`, `project_orthogonal_cofactor_basis` |
| [`baselines.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/baselines.py) | Differentiable JAX continuous-time suite | `DynamicalModelFamily` (16 families), `ClosedLoopModelFamily` (10 families), `ModelSpec`, `ClosedLoopSpec`, `build_jax_rollout`, `build_closed_loop_jax_rollout`, `fit_dynamical_model`, `fit_closed_loop_network`, `fit_two_stage_memdyn_ortho`, `counterfactual_source_attribution` |
| [`discrete_baselines.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/discrete_baselines.py) | Pure-JAX discrete comparators | `DiscreteModelFamily` (`DLINEAR`, `GRU`, `TRANSFORMER`), `fit_discrete_open_loop`, `fit_discrete_closed_loop`, `discrete_counterfactual_attribution` |
| [`theory.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/theory.py) | Numerical theorem & corollary audits | `verify_general_s_covariance_crosstalk_theorem`, `verify_selective_ssm_crosstalk_corollary`, `verify_closed_loop_stability_and_identifiability_theorem`, `verify_unit_dc_gain_and_second_order_vs_local_ltc`, `verify_iso_expression_proposition`, `verify_orthogonal_cofactor_invariance_proposition`, `verify_ortho_ood_generalization_theorem` |
| [`identification.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/identification.py) | Theorem 2 swap & schedule design | `swap_singular_values`, `invert_swap_waveforms`, `exact_swap_cancellation_accuracy`, `template_margin_lower_bound`, `ar1_innovation_schedule_bound`, `paired_schedule_certificate` |
| [`training.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/training.py) | Frozen-readout JAX rate trainer | `FrozenReadoutParams`, `make_rate_starts`, `build_jax_frozen_readout_solver`, `fit_frozen_readout_rates` |
| [`multitf_benchmark.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/multitf_benchmark.py) | 8-source correlation-shift generator | `MultiTFWorld`, `generate_multitf_world` |
| [`powergrid.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/powergrid.py) | IEEE 39-bus Kron-reduced simulator | `PowerGridWorld`, `compute_ieee39_kron_admittance`, `generate_ieee39_powergrid_world` |
| [`simulators.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/simulators.py) | Occupancy & mass-action buffers | `SyntheticNetwork`, `build_synthetic_network`, `simulate_occupancy_network`, `simulate_buffered_network` |
| [`datasets.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/datasets.py) | Biological dataset loaders *(requires `[experiments]`)* | `fetch_and_prepare_hipsc_perturbseq`, `fetch_and_prepare_marson_cd4t_perturbseq`, `fetch_and_prepare_emt_withdrawal`, Msn2, macrophage & NF-κB loaders |
| [`cross_domain_datasets.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/cross_domain_datasets.py) | Physical/social/financial loaders *(requires `[experiments]`)* | `load_beijing_air_quality`, `load_metr_la_traffic`, `load_binance_market_contagion`, `load_reddit_temporal_network` |
| [`cli.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/src/memdyn/cli.py) | Diagnostic CLI | `memdyn-info [--check]` / `python -m memdyn [--check]` |

---

## Reproducing Paper Results (`experiments/`)

All paper data-collection, verification, benchmark, and figure/table scripts live under [`experiments/`](https://github.com/AI-MathPhys/MemDyn/tree/main/experiments) and import directly from `memdyn`. See [`REPRODUCIBILITY.md`](https://github.com/AI-MathPhys/MemDyn/blob/main/REPRODUCIBILITY.md) for the exact claim-to-script-and-archive mapping.

### Step 1 — Verify Archived Claims, Theorems & Unit Tests (No Downloads Required)

```bash
# Verify all 22 SHA-256 design locks, 19 claim-ledger files & live double-precision Msn2 RK4 replays (~2 s)
python -m experiments.run_suite --group reproduce

# Deterministic numerical proof verification (Theorem 1, Proposition 1, Theorem 2; ~2 s)
python -m experiments.run_suite --group verify

# Rebuild all 19 LaTeX benchmark tables (output/tables/) & diagnostic panels (output/figures/)
python -m experiments.run_suite --group figures

# Run the full pytest suite
pytest -q
```

### Step 2 — Collect Public Empirical Datasets (Required Only to Re-Run From Raw Data)

Raw third-party datasets are **not** redistributed in this repository; each remains governed by its upstream license in [`DATA_LICENSES.md`](https://github.com/AI-MathPhys/MemDyn/blob/main/DATA_LICENSES.md). Pre-processed, multi-license dataset bundles (`39.96 MB` total archive including the compact `917 KB` derived `GSE314342` CD4+ T-cell cache; excluding Elsevier OA User License v1.0 datasets) are archived on [Zenodo (`10.5281/zenodo.24874726`)](https://doi.org/10.5281/zenodo.24874726) as drop-in ZIPs with per-dataset `LICENSE.txt`, `ATTRIBUTION.md`, and `MANIFEST.json`. Alternatively, use [`experiments/fetch_data.py`](https://github.com/AI-MathPhys/MemDyn/blob/main/experiments/fetch_data.py) to inspect licenses, download directly from official upstream hosts, and verify SHA-256 checksums:

```bash
# Inspect all 10 datasets, sizes, and upstream license terms
python -m experiments.fetch_data --list
python -m experiments.fetch_data --licenses

# Download standard auto-fetchable datasets (~1.0 GB total; excludes 16 GB GSE314342)
python -m experiments.fetch_data --all-auto --accept-licenses

# Optional: download ONLY permissively licensed datasets (CC BY / MIT / open GEO)
python -m experiments.fetch_data --all-auto --only-permissive --accept-licenses

# Optional: download the 16 GB primary human CD4+ T-cell CRISPRi screen (GSE314342)
python -m experiments.fetch_data --dataset marson_cd4t --accept-licenses

# Verify checksums of already-downloaded files
python -m experiments.fetch_data --verify-only

# Optional: point experiment scripts to a custom data directory
eval "$(python -m experiments.fetch_data --data-dir /path/to/raw --env)"
```

### Step 3 — Re-Run Benchmark Suites or Individual Scripts

```bash
# List all groups and scripts
python -m experiments.run_suite --list

# Primary matched-budget benchmark suites + gauge-invariant hysteresis portraits
python -m experiments.run_suite --group core

# Controlled cyclic double-KO, sensitivity ablations, and trajectory exports
python -m experiments.run_suite --group controlled

# Standalone biological suites (hiPSC, yeast cross-readout/LOPO, macrophage, NF-kB)
python -m experiments.run_suite --group biology

# Or run a single script
python -m experiments.run_suite --script run_cyclic_double_ko.py
```

---

## Summary of Main Paper Benchmarks

Selected cross-domain trajectory prediction MSE values under matched task protocols (lower is better; complete multi-model tables & two-sided Holm–Bonferroni tests in `output/tables/` and Appendix D):

| Task | MemDyn MSE | Reference Model | Reference MSE | Highlight |
| :--- | ---: | :--- | ---: | :--- |
| **Cyclic 12-world 2-KO** (0-shot) | **0.0503** | Local Constant | 0.0623 | −19.2% vs. Local Const; −73–77% vs. Mamba/CfC/LTC/PerturbODE |
| **Beijing AQ** (4-season LOSO, Δ*u*) | 0.498 | CfC (fixed) | **0.493** | Every ODE (`0.493–0.522`) beats all discrete baselines (`0.531–0.566`) |
| **METR-LA** (*S* = 207, 1-h rollout) | **0.1309** | Local Constant (+sm) | 0.1318 | #1 of 15 models; 18.7× fewer memory params than Coupled Adaptive |
| **IEEE 39-bus ODE** (*N*−2 outage) | **0.0259** | Local Constant (+sm) | **0.0259** | −27% vs. Latent ODE (`0.0355`); 0.897 corridor AUROC |
| **Binance** (16 assets, Aug 2024) | 1.007 | DLinear (discrete) | **0.807** | Hidden BTC+ETH PO: **MemDyn-Ortho leads all ODEs (`0.954`)** |
| **SNAP Reddit** (non-overlapping) | 1.119 | DLinear (discrete) | **0.8591** | Fixed-grid weekly lags favor DLinear (near-chance graph AUROC) |
| **Human CD4⁺ T cells** (*S* = 128) | 0.6472 | Regularized ODEs | 0.6469–0.6472 | **1.27× raw CollecTRI AP** (vs. 1.14× Mamba, 1.10× Depthwise SSM) |
| **Human EMT withdrawal** (`GSE147405`) | 0.276 | Depthwise SSM (+Γ) | **0.260** | MemDyn-Ortho `0.271` (within 0.25 SE) |
| **Yeast Msn2** (10 unseen trains) | 0.0346 | Coupled Adaptive | **0.0223** | Unsupervised chromatin washout: **84.0 vs. 48.1 min** (`1.75×`) |
| **6-of-8 Partial Obs.** (12 worlds) | **0.2884** (`Ortho`) | MemDyn (obs. only) | 0.3457 | Full-model attr. RMSE **0.1689** (vs. 0.1856 unproj., 0.0% S1 drift) |

<p align="center">
  <img src="https://raw.githubusercontent.com/AI-MathPhys/MemDyn/main/figures/MemDyn_Figure2_summary.png" width="95%" alt="Figure 2: Nine-panel empirical validation summary of MemDyn"/>
</p>

---

## Repository Structure

```text
MemDyn/
├── src/memdyn/               # Lean installable JAX/NumPy/SciPy library (15 modules + py.typed)
├── experiments/              # Paper reproduction suite: fetch_data.py, run_suite.py, verify_theory.py,
│   └── legacy/               #   reproduce_all.py, build_paper_assets.py, fair suites & legacy scripts
├── examples/                 # 3 runnable library quickstarts (open-loop, closed-loop, MemDyn-Ortho)
├── tests/                    # Pytest unit, API, gradient-flow, theory & SHA-256 reproducibility tests
├── results/                  # 22 SHA-256 design_lock.json manifests, claim_ledger.json & score archives
├── figures/                  # Main (overview, Fig. 1, Fig. 2) & supplementary manuscript figures
├── output/tables/            # Generated LaTeX benchmark tables (.tex)
├── manuscript/               # Compiled 40-page MemDyn manuscript PDF
├── CITATION.cff              # Machine-readable citation metadata
├── DATA_LICENSES.md          # Upstream dataset licenses, DOIs & terms of use
├── REPRODUCIBILITY.md        # Complete theorem / figure / table -> script & archive map
├── pyproject.toml            # PEP 621 `memdyn` pip package definition
└── LICENSE                   # MIT License
```

---

## Citation

```bibtex
@article{pelissier2026memdyn,
  title   = {MemDyn: Learning Interacting Dynamical Systems with Source-Isolated Adaptive Memory},
  author  = {P{\'e}lissier, Aur{\'e}lien},
  year    = {2026},
  doi     = {10.5281/zenodo.24874726},
  url     = {https://github.com/AI-MathPhys/MemDyn}
}
```

Machine-readable citation metadata is provided in [`CITATION.cff`](https://github.com/AI-MathPhys/MemDyn/blob/main/CITATION.cff).

## License

Released under the [MIT License](https://github.com/AI-MathPhys/MemDyn/blob/main/LICENSE).
