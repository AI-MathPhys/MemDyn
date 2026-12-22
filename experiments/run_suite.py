"""Unified experiment dispatcher for MemDyn paper reproduction.

Examples
--------
List all registered paper experiments and groups::

    python -m experiments.run_suite --list

Verify all 22 SHA-256 design locks, 19 claim-ledger files & live ODE replays (~2 s)::

    python -m experiments.run_suite --group reproduce

Run deterministic numerical verification of Theorem 1, Proposition 1 & Theorem 2 (~2 s)::

    python -m experiments.run_suite --group verify

Rebuild all 19 LaTeX tables and diagnostic figures into ``output/``::

    python -m experiments.run_suite --group figures

Run an individual script::

    python -m experiments.run_suite --script run_cyclic_double_ko.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

EXP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXP_ROOT.parent

GROUPS: dict[str, list[tuple[str, str]]] = {
    "reproduce": [
        ("reproduce_all.py", "Verify 22 SHA-256 design locks, 19 claim-ledger files & live Msn2 RK4 replays"),
    ],
    "verify": [
        ("verify_theory.py", "Deterministic proof audits for Theorem 1(i)–(iii), Proposition 1(i)–(iii) & Theorem 2"),
    ],
    "figures": [
        ("build_paper_assets.py", "Rebuild all 19 LaTeX tables (output/tables/) and diagnostic panels (output/figures/)"),
    ],
    "core": [
        ("run_fair_open_loop_suite.py", "Equal-budget open-loop suite (Beijing u/Δu/PO6, 24-world Multi-TF, 6/8 PO, Thm 1(iii), EMT, Binance, Yeast, S=8..512)"),
        ("run_fair_closed_loop_suite.py", "Matched closed-loop suite (S=207 METR-LA, IEEE-39 hollow/+sm, non-overlapping Reddit, S=128 CD4+ T-cell)"),
        ("run_cross_domain_portraits.py", "Gauge-invariant RK4 step-response hysteresis portraits (Beijing, Binance, METR-LA ctrl, Yeast)"),
    ],
    "controlled": [
        ("run_cyclic_double_ko.py", "12 cyclic closed-loop feedback networks: single-KO -> zero-shot double-KO & graph recovery"),
        ("run_sensitivity_ablations.py", "Channel count R, observation noise sigma & irregular time-point dropout ablations"),
        ("export_trajectory_examples.py", "Continuous-time trajectory exports for mechanism comparison panels"),
    ],
    "theory_validation": [
        ("run_feedback_identifiability.py", "Theorem 1(ii) & App. A.5: direct & pairwise interaction recovery under feedback and noise"),
        ("run_yeast_asymmetry_control.py", "Proposition 2: complementarity-constrained adaptive MemDyn control on yeast Msn2"),
        ("run_channel_disambiguation.py", "Proposition 3 & App. A.9: resolving ambiguous channel decompositions via a second source"),
        ("run_expressivity_rank_boundary.py", "Proposition 4 & App. A.10: rank-one pairwise expressivity boundary vs. multi-summary readout"),
        ("build_theory_validation_figure.py", "Build 6-panel supplementary theory-validation figure (PDF/SVG/PNG)"),
    ],
    "biology": [
        ("run_hipsc_closed_loop.py", "Longitudinal human iPSC CRISPR Perturb-seq (GSE213069, 23 TFs x 103 genes + ChIP-Atlas)"),
        ("run_msn2_joint_and_transfer.py", "Yeast Msn2 2x2 cross-readout swaps & LOPO shared-filter transfer"),
        ("run_macrophage_multitf.py", "Mouse macrophage 4-TF 14-stimulus RNA-seq (477 GRS genes)"),
        ("run_nfkb_ortho.py", "MemDyn-Ortho unmeasured cofactor benchmark on 177-gene fibroblast washout"),
    ],
    "legacy": [
        ("legacy/run_beijing_air_quality.py", "Standalone UCI Beijing Air Quality LOSO benchmark"),
        ("legacy/run_metr_la_traffic.py", "Standalone METR-LA S=64 corridor benchmark"),
        ("legacy/run_powergrid_n2.py", "Standalone IEEE 39-Bus N-1 -> N-2 benchmark"),
        ("legacy/run_financial_contagion.py", "Standalone Binance 16-asset contagion benchmark"),
        ("legacy/run_reddit_temporal.py", "Standalone SNAP Reddit S=24 benchmark"),
        ("legacy/run_cd4t_closed_loop.py", "Standalone human CD4+ T-cell GSE314342 benchmark"),
        ("legacy/run_emt_withdrawal_forecast.py", "Standalone human EMT GSE147405 withdrawal benchmark"),
        ("legacy/run_emt_withdrawal_closed_loop.py", "Standalone human EMT closed-loop perturbation script"),
        ("legacy/run_multitf_factorial.py", "Standalone 24-world multi-source factorial script"),
        ("legacy/run_partial_obs_ortho.py", "Standalone 6-of-8 PO & LTC separation script"),
        ("legacy/run_interpretability_and_scaling.py", "Standalone yeast rate portrait & S=8..512 scaling script"),
        ("legacy/run_open_loop_upgrades.py", "Standalone v1 open-loop discrete & ortho upgrades script"),
        ("legacy/run_self_memory_and_discrete_closed_loop.py", "Standalone v1 self-memory & discrete closed-loop script"),
    ],
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.run_suite",
        description="Run MemDyn verification, figure/table generation, or benchmark suites.",
    )
    parser.add_argument("--list", action="store_true", help="List all experiment groups and scripts.")
    parser.add_argument("--group", choices=list(GROUPS), help="Run every script in a group sequentially.")
    parser.add_argument("--script", type=str, help="Run a single script relative to experiments/.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args, extra = parser.parse_known_args(argv)

    if args.list or (not args.group and not args.script):
        for gname, items in GROUPS.items():
            print(f"\n[{gname}]")
            for rel, desc in items:
                print(f"  {rel:52s} {desc}")
        return 0

    to_run: list[Path] = []
    if args.group:
        to_run.extend(EXP_ROOT / rel for rel, _ in GROUPS[args.group])
    if args.script:
        to_run.append(EXP_ROOT / args.script)

    for script_path in to_run:
        if not script_path.exists():
            print(f"Error: script not found: {script_path}", file=sys.stderr)
            return 1
        cmd = [sys.executable, str(script_path), *extra]
        print(f"==> Running: {' '.join(cmd)}")
        if not args.dry_run:
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
            if res.returncode != 0:
                return res.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
