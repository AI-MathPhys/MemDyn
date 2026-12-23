# Reproducing MemDyn

[Paper](manuscript/MemDyn_manuscript.pdf) · [Figures](figures/README.md) · [Source](manuscript/main.tex) · [Data and licenses](DATA_LICENSES.md) · [Library examples](examples/)

Choose a starting point.

| Goal | Starting command after installation | Inputs |
| --- | --- | --- |
| Check the reported results | `python -m experiments.run_suite --group reproduce` | Included archives |
| Print the nine Table 2 comparisons | `python -m experiments.table2` | Included archives, Python standard library |
| Run a small experiment | `python -m experiments.run_suite --script run_channel_disambiguation.py` | Simulated |
| Rebuild the PDF and its 27 tables | `python -m experiments.run_suite --group paper` | Included source and figure files, pdfLaTeX |
| Refit a model | [Choose an experiment below](#experiment-index) | Simulations or [upstream data](#data-and-compute) |

## Install from a checkout

Use Python 3.11 or newer. From a terminal with Git installed, run the following. In Windows PowerShell replace the activation line with `.venv\Scripts\Activate.ps1`.

```bash
git clone https://github.com/AI-MathPhys/MemDyn.git
cd MemDyn
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[experiments,dev]"
python -m memdyn --check
```

The PyPI wheel contains the library. Run the commands below from the repository root so Python can also find `experiments` and `results`.

## Check the reference results

```bash
python -m experiments.run_suite --group reproduce
python -m experiments.table2
python -m experiments.run_suite --group verify
python -m pytest -q
```

- **Archive check.** Expect 26 design hashes, 19 source files from the [claim ledger](results/claim_ledger.json), and two Msn2 trajectory replays. The tests bound each replay error by `5e-6`. A design hash checks the recorded experimental settings. It cannot establish that every score is correct.
- **Table 2.** [The reader](experiments/table2.py) selects the same model variants, endpoints and comparator keys as the manuscript. For example, the 207-sensor row gives 0.1309 and 0.1318. The grid row gives 0.0259 twice after rounding. Earlier internal names such as `memgrn` and `cl_memgrn` remain in the archives to preserve checksums.
- **Numerics.** [The checks](experiments/verify_theory.py) exercise source isolation, steady-state gain, delayed peaks, feedback inversion, residual projection, pulse exchange and the AR(1) schedule bound. They write `output/qa/theory_verification.json`. Some function names use earlier theorem numbers. Use the statements and proofs in the final paper for numbering.
- **Retraining.** The main scripts write to `output/reruns/<experiment>/`. Repeating a script replaces that run's output. After fitting both matched suites and iPSC, use `python -m experiments.table2 --results output/reruns`. Compare metrics at the reported precision and inspect variability across seeds. JAX versions, hardware and parallelism can affect numerical results and timing.

## Experiment index

Each script link opens the implementation. Use `python -m experiments.run_suite --script NAME.py` with its filename. For the older protocols, use `python -m experiments.run_appendix TASK`. Add `--dry-run` to either command to inspect the steps.

### Main figures and tables

| Paper item | What to check | Code and archived results |
| --- | --- | --- |
| [Figure 1](figures/Figure_1.pdf) | Filter equations, delayed peaks, unit gain | [Reference dynamics](src/memdyn/dynamics.py) and [numerical checks](experiments/verify_theory.py). The figure is a schematic. |
| [Figure 2](figures/Figure_2.pdf) a–c | Correlation shift, short pulses, double knockouts | [Open-loop scores](results/fair_open_loop/scores.json), [cyclic scores](results/cyclic_double_ko/scores.json). See S1–S2 below. |
| Figure 2 d–f | Feedback inversion, channel pairing, traffic and grid forecasts | [Feedback](results/feedback_identifiability/scores.json), [channel recovery](results/channel_disambiguation/scores.json), [closed loop](results/fair_closed_loop/scores.json) |
| Figure 2 g–i | SIP18 trace, constrained rates, promoter recovery | [Trajectories](results/trajectory_examples.npz), [rate constraints](results/yeast_asymmetry_control/scores.json), [portraits](results/cross_domain_portraits/scores.json) |
| Tables 1–3 | Tasks and splits, forecast MSE, baseline architectures | [Table 2 reader](experiments/table2.py), [continuous](src/memdyn/baselines.py) and [discrete](src/memdyn/discrete_baselines.py) baselines. Tables 1 and 3 describe protocols. |

### Controlled networks and forecasting

| Figure or table | Experiment | Script or appendix task | Reference output |
| --- | --- | --- | --- |
| [S1](figures/Figure_S1.pdf), 4 | Additive and cooperative networks, transient recovery | [run_fair_open_loop_suite.py](experiments/run_fair_open_loop_suite.py) | [Open loop](results/fair_open_loop/scores.json), keys `multitf_24world` and `ltc_and_dssm_separation` |
| 5 | Adaptive rates with occupancy, constant kinetics and buffering | `occupancy`, `buffer` | [Pulse](results/stage3/neural_rate_pulse/test_scores.json), [buffer](results/stage3/neural_rate_buffer/test_scores.json), [short budget](results/stage3/neural_rate_buffer/short_budget/test_scores.json) |
| 6 | Fast, slow and biphasic responses | `multiscale` | [Multiscale](results/stage3/multiscale_gw/scores.json) |
| [S2](figures/Figure_S2.pdf), 7 | Unseen double knockouts, graph recovery | [run_cyclic_double_ko.py](experiments/run_cyclic_double_ko.py), [export_trajectory_examples.py](experiments/export_trajectory_examples.py) | [Cyclic](results/cyclic_double_ko/scores.json), [example curves](results/trajectory_examples.npz) |
| 8 | Number of channels, noise and missing observations | [run_sensitivity_ablations.py](experiments/run_sensitivity_ablations.py) | [Sensitivity](results/sensitivity_ablations/scores.json) |
| [S3](figures/Figure_S3.pdf), 9 | Raw and anchored Beijing inputs, storms, financial transfer | [run_fair_open_loop_suite.py](experiments/run_fair_open_loop_suite.py) | [Open loop](results/fair_open_loop/scores.json) |
| S3, 10–11 | Full METR-LA panel, IEEE 39-bus outages, non-overlapping Reddit windows | [run_fair_closed_loop_suite.py](experiments/run_fair_closed_loop_suite.py) | [Closed loop](results/fair_closed_loop/scores.json) |

### Regulation and recovery

| Figure or table | Experiment | Script or appendix task | Reference output |
| --- | --- | --- | --- |
| [S4](figures/Figure_S4.pdf), 12 | Human iPSC perturbations | [run_hipsc_closed_loop.py](experiments/run_hipsc_closed_loop.py) | [iPSC](results/hipsc_closed_loop/scores.json) |
| S4, 13–14 | T-cell ranking and EMT withdrawal | [Closed-loop suite](experiments/run_fair_closed_loop_suite.py), [open-loop suite](experiments/run_fair_open_loop_suite.py) | [CD4](results/fair_closed_loop/scores.json), [EMT](results/fair_open_loop/scores.json) |
| [S5](figures/Figure_S5.pdf), 15 | Mouse macrophage regulator assignment | [run_macrophage_multitf.py](experiments/run_macrophage_multitf.py) | [Macrophage](results/macrophage_multitf/scores.json) |
| [S6](figures/Figure_S6.pdf), 16–19 | Yeast protocols, joint fits, readout swaps and held-out promoters | [Open-loop suite](experiments/run_fair_open_loop_suite.py), [run_msn2_joint_and_transfer.py](experiments/run_msn2_joint_and_transfer.py), `yeast` | [Joint fits](results/fair_open_loop/scores.json), [transfer](results/msn2_joint_and_cross_readout/scores.json), [six promoters](results/stage3/msn2_six_promoter_rates/scores.json) |
| [S7](figures/Figure_S7.pdf), 20–21 | Reset, RTN2 controls, loading and recovery | `yeast`, [run_yeast_asymmetry_control.py](experiments/run_yeast_asymmetry_control.py), [run_cross_domain_portraits.py](experiments/run_cross_domain_portraits.py) | [Reset](results/stage3/msn2_memory_reset/scores.json), [rate inputs](results/stage3/msn2_rtn2_rate_inputs/scores.json), [switch](results/stage3/msn2_rtn2_switch_neural/scores.json), [constant](results/stage3/msn2_rtn2_constant_rates/scores.json), [constrained](results/yeast_asymmetry_control/scores.json) |
| [S8](figures/Figure_S8.pdf) | On/off ratios across systems, including the 64-sensor control | [run_cross_domain_portraits.py](experiments/run_cross_domain_portraits.py) | [Portraits](results/cross_domain_portraits/scores.json) |

### Hidden drivers, scaling and interventions

| Figure or table | Experiment | Script or appendix task | Reference output |
| --- | --- | --- | --- |
| [S9](figures/Figure_S9.pdf), 22–23 | Hidden sources, residual correction, fibroblast washout | [Open-loop suite](experiments/run_fair_open_loop_suite.py), [run_nfkb_ortho.py](experiments/run_nfkb_ortho.py) | [Partial observation](results/fair_open_loop/scores.json), [NF-κB](results/nfkb_ortho/scores.json) |
| 24 | Shared oscillator and delayed edges | `oscillator` | [Common driver](results/stage3/mixed_directed_memory/scores.json) |
| [S10](figures/Figure_S10.pdf), 25–26 | Filter and total parameter counts, time per step and suite runtimes | [Open-loop suite](experiments/run_fair_open_loop_suite.py) and the timed scripts above | [Scaling](results/fair_open_loop/scores.json), key `scaling_s8_to_s512`. Table 26 reports original wall times. |
| [S11](figures/Figure_S11.pdf) a–c | Feedback, pairwise regression and rank limits | [run_feedback_identifiability.py](experiments/run_feedback_identifiability.py), [run_expressivity_rank_boundary.py](experiments/run_expressivity_rank_boundary.py) | [Feedback](results/feedback_identifiability/scores.json), [rank](results/expressivity_rank_boundary/scores.json) |
| Figure 2e, Appendix H.1 | Partner clamp and ambiguous channel assignments | [run_channel_disambiguation.py](experiments/run_channel_disambiguation.py) | [Pairing](results/channel_disambiguation/scores.json) |
| S11d, 27, Appendix H.3–H.4 | Pulse exchange and five observation times | `swap`, `timing` | [Exchange](results/stage3/strength_swap_replication/scores.json), [chosen times](results/stage3/paired_time_certificate/selected_times.json), [test estimates](results/stage3/paired_time_certificate/test_scores.json) |

## Data and compute

Inspect the [upstream terms](DATA_LICENSES.md) before downloading. To fetch only the yeast data after accepting its terms, run the first two commands for information, then the third for the download.

```bash
python -m experiments.fetch_data --list
python -m experiments.fetch_data --licenses
python -m experiments.fetch_data --dataset msn2 --accept-licenses
```

The default root is `data/raw/`. For a custom root use the fetcher's `--data-dir` and set `MEMDYN_DATA_DIR` to the same absolute directory for training. The [Zenodo archive](https://doi.org/10.5281/zenodo.24874725) contains selected processed datasets. Check the dataset-specific instructions before substituting a processed cache.

| Script or group | Dataset keys |
| --- | --- |
| Matched open loop | `beijing_aq`, `emt_gse147405`, `financial_defi`, `msn2` |
| Matched closed loop | `metr_la`, `reddit_temporal`, `marson_cd4t` (about 16 GB for the raw screen). IEEE 39-bus is simulated. |
| Cross-domain portraits | `beijing_aq`, `financial_defi`, `metr_la`, `msn2` |
| Standalone biology | `hipsc_perturbseq`, `msn2`, `macrophage`, `nfkb` for their respective scripts |
| Trajectory export, constrained yeast rates and appendix tasks `single` and `yeast` | `msn2` |
| Other appendix tasks, feedback, rank, channel pairing, cyclic and sensitivity | Simulated inputs |

Use `python -m experiments.run_suite --list` to see groups. For example, `python -m experiments.run_suite --group core --dry-run` lists the two matched suites and portraits. The full open- and closed-loop suites took about 404 and 145 minutes respectively on the paper's 64-core CPU with 12–24 workers. A laptop can take considerably longer. Each matched suite runs multiple datasets together.

The [appendix runner](experiments/run_appendix.py) creates a fresh directory under `output/appendix/`. The [original protocol scripts](experiments/appendix/) use their own design files, seeds and freeze checks. Inspect the steps with `python -m experiments.run_appendix timing --dry-run`. The timing task includes the swap fits, then searches schedules and evaluates them on fresh networks. The selected progression and local search tied. The reported 2.02 percentage point improvement compares that progression with evenly spaced samples across the full window.

Run `python -m experiments.run_appendix single` to refit the original single-pulse models and score the held-out 30-minute pulse against the [reference](results/stage3/neural_rate_msn2_transfer/scores.json). The `yeast` task starts from the supplied [single-pulse weights and training arrays](results/stage3/neural_rate_msn2_transfer/) and [repeated-pulse drivers](results/stage3/msn2_repeated_pulses/). These inputs are deliberately frozen for the rate and reset experiments. The joint-training suite fits separate models. The `legacy` group contains earlier comparisons with different splits or panel sizes and can write to the original result paths. Use the matched suites above for the paper.

## Publication files and diagnostic plots

The [paper build](experiments/build_manuscript.py) runs pdfLaTeX three times in `output/paper/` and writes `main.pdf`. The bibliography and 27 tables are inline. The final figure PDFs are supplied as artwork. The overview preview renders the equation overlay from page 1.

`python -m experiments.run_suite --group figures` regenerates eight earlier diagnostic plots and 19 table fragments under `output/`. Those layouts and labels predate the final paper. The six-panel [theory diagnostic](experiments/build_theory_validation_figure.py) also uses a different layout. For the exact panels used in the publication, use the [figure index](figures/README.md).
