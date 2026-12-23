"""Build the 6-panel supplementary figure validating MemDyn's identifiability & expressivity theory.

Panels (3x2 grid, 5.50 in ICLR textwidth, vector PDF/SVG + 300-DPI PNG):
  a: Direct interaction recovery versus feedback strength rho(P K) (Theorem 1(ii))
  b: Direct recovery robustness to measurement noise sigma at rho(P K) = 0.70
  c: Pairwise interaction Gamma_{ikj} recovery under clamps and feedback (Appendix A.5)
  d: Yeast repeated-pulse prediction with and without kinetic asymmetry (Proposition 2)
  e: Resolving ambiguous channel decompositions with a second source (Proposition 3)
  f: Rank-one pairwise expressivity boundary vs. Eckart-Young floor (Proposition 4)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "output" / "reruns"
OUT_DIRS = [ROOT / "output" / "figures"]

TEXTWIDTH_IN = 5.50

PALETTE = {
    "navy": "#1D4E89",
    "teal": "#008B72",
    "amber": "#D97706",
    "crimson": "#B8334A",
    "violet": "#6D4C94",
    "slate": "#5A6577",
    "steel": "#2F6EA6",
    "light_gray": "#F4F6F8",
    "ink": "#1E293B",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.5,
        "axes.titlesize": 7.9,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.3,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.2,
        "axes.linewidth": 0.72,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "none",
        "legend.framealpha": 0.88,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def _tag(ax: plt.Axes, letter: str) -> None:
    ax.annotate(
        letter,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(-27.0, 6.0),
        textcoords="offset points",
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
    )


def _load(suite: str) -> dict:
    path = RESULTS / suite / "scores.json"
    if not path.is_file():
        path = ROOT / "results" / suite / "scores.json"
    return json.loads(path.read_text(encoding="utf-8"))


def build_figure(stem: str = "fig_s_theory_validation") -> list[Path]:
    exp_a = _load("feedback_identifiability")
    exp_b = _load("yeast_asymmetry_control")
    exp_c = _load("channel_disambiguation")
    exp_d = _load("expressivity_rank_boundary")

    fig, axes = plt.subplots(3, 2, figsize=(TEXTWIDTH_IN, 6.75))
    fig.subplots_adjust(
        left=0.115, right=0.978, top=0.952, bottom=0.064, wspace=0.39, hspace=0.46
    )

    # ------------------------------------------------------------------
    # Panel a: Direct interaction recovery vs. feedback strength rho(PK)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    _tag(ax, "a")
    sw_fb = exp_a["sweep_feedback_strength"]
    rhos = np.array([float(k) for k in sw_fb.keys()])
    series_a = [
        ("feedback_regularized", "Feedback-inv. (reg.)", PALETTE["navy"], "o", "-"),
        ("feedback_corrected", "Feedback-inv.", PALETTE["teal"], "s", "--"),
        ("naive_equilibrium", "Naive equilibrium", PALETTE["crimson"], "^", "-"),
        ("raw_sensitivity", "Raw KO sensitivity", PALETTE["slate"], "d", ":"),
    ]
    for key, label, color, mk, ls in series_a:
        y = np.array([sw_fb[k][key]["ap"] for k in sw_fb.keys()])
        se = np.array([sw_fb[k][key]["ap_se"] for k in sw_fb.keys()])
        ax.errorbar(rhos, y, yerr=se, color=color, marker=mk, ls=ls, lw=1.2, ms=3.3, capsize=1.7, label=label)
    ax.set_xlabel(r"Feedback spectral radius $\rho(PK)$")
    ax.set_ylabel("Direct edge AP")
    ax.set_title("Direct recovery vs. feedback")
    ax.set_ylim(0.24, 1.06)
    ax.grid(axis="y", color="#E2E8F0", lw=0.5, alpha=0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.56, 0.01), handlelength=1.4, borderpad=0.2, labelspacing=0.18)

    # ------------------------------------------------------------------
    # Panel b: Robustness to measurement noise at rho(PK) = 0.70
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    _tag(ax, "b")
    sw_n = exp_a["sweep_measurement_noise"]
    sigmas = np.array([float(k) for k in sw_n.keys()])
    for key, label, color, mk, ls in series_a:
        y = np.array([sw_n[k][key]["rel_error"] for k in sw_n.keys()])
        se = np.array([sw_n[k][key]["rel_error_se"] for k in sw_n.keys()])
        ax.errorbar(sigmas, y, yerr=se, color=color, marker=mk, ls=ls, lw=1.2, ms=3.3, capsize=1.7, label=label)
    ax.set_yscale("log")
    ax.set_xlabel(r"Equilibrium noise SD $\sigma$")
    ax.set_ylabel(r"Relative error $\|\hat{W}-W\|_F/\|W\|_F$")
    ax.set_title(r"Noise robustness ($\rho(PK)=0.70$)")
    ax.set_ylim(0.11, 22.0)
    ax.grid(axis="y", color="#E2E8F0", lw=0.5, alpha=0.8)
    ax.legend(loc="upper left", ncol=2, columnspacing=0.6, handlelength=1.2, borderpad=0.18, labelspacing=0.18, fontsize=5.7)

    # ------------------------------------------------------------------
    # Panel c: Pairwise interaction Gamma_{ikj} recovery
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    _tag(ax, "c")
    sw_p = exp_a["sweep_pairwise_recovery"]
    p_sigmas = np.array([float(k) for k in sw_p.keys()])
    series_c = [
        ("open_loop_clamp", "Open-loop clamps", PALETTE["navy"], "o", "-"),
        ("feedback_finite_regularized", "Feedback finite-KO", PALETTE["teal"], "s", "-"),
        ("feedback_hessian", "Feedback Hessian", PALETTE["amber"], "v", "--"),
        ("feedback_naive_double_ko", "Naive double-KO", PALETTE["crimson"], "^", ":"),
    ]
    for key, label, color, mk, ls in series_c:
        y = np.array([sw_p[k][key]["ap"] for k in sw_p.keys()])
        se = np.array([sw_p[k][key]["ap_se"] for k in sw_p.keys()])
        ax.errorbar(p_sigmas, y, yerr=se, color=color, marker=mk, ls=ls, lw=1.2, ms=3.3, capsize=1.7, label=label)
    ax.set_xlabel(r"Measurement noise SD $\sigma$")
    ax.set_ylabel(r"Pairwise $\Gamma$ edge AP")
    ax.set_title(r"Pairwise $\Gamma$ recovery")
    ax.set_ylim(0.0, 1.07)
    ax.grid(axis="y", color="#E2E8F0", lw=0.5, alpha=0.8)
    ax.legend(loc="upper right", handlelength=1.4, borderpad=0.2, labelspacing=0.18)

    # ------------------------------------------------------------------
    # Panel d: Yeast prediction with & without kinetic asymmetry (log MSE)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    _tag(ax, "d")
    by_prom = exp_b["by_promoter"]
    proms = ["DCS2", "HXK1", "DDR2", "TKL2", "SIP18", "ALD3", "RTN2"]
    x_pos = np.arange(len(proms))
    w_bar = 0.26
    mse_const = np.array([by_prom[g]["constant"]["ens_mse"] for g in proms])
    mse_comp = np.array([by_prom[g]["comp_memory_a0.8"]["ens_mse"] for g in proms])
    mse_std = np.array([by_prom[g]["std_memory"]["ens_mse"] for g in proms])
    h_vals = np.array([by_prom[g]["std_memory"]["diagnostics_by_alpha"]["0.8"]["H"] for g in proms])

    ax.bar(x_pos - w_bar, mse_const, width=w_bar, color=PALETTE["slate"], alpha=0.82, label=r"Const. ($\mathcal{H}{\equiv}1$)")
    ax.bar(x_pos, mse_comp, width=w_bar, color=PALETTE["amber"], alpha=0.92, label=r"Comp. ($\mathcal{H}{\equiv}1$)")
    ax.bar(x_pos + w_bar, mse_std, width=w_bar, color=PALETTE["navy"], alpha=0.95, label=r"MemDyn ($\mathcal{H}{\neq}1$)")

    ax.set_yscale("log")
    ax.set_ylim(0.004, 2.2)
    ax.axvline(1.5, color="#94A3B8", ls="--", lw=0.7)
    ax.axvline(5.5, color="#CBD5E1", ls=":", lw=0.7)
    ax.text(0.5, 0.56, "Fast", ha="center", va="bottom", fontsize=6.0, color=PALETTE["slate"])
    ax.text(3.5, 0.56, "Slow / remodeled", ha="center", va="bottom", fontsize=6.0, color=PALETTE["ink"])
    ax.text(6.0, 0.56, "Int.", ha="center", va="bottom", fontsize=5.8, color=PALETTE["slate"])

    xlabels = [f"{g}\n({h:.1f}x)" for g, h in zip(proms, h_vals, strict=True)]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(xlabels, fontsize=5.6)
    ax.set_ylabel("10-train recovery MSE")
    ax.set_title("Yeast: complementarity control")
    ax.grid(axis="y", color="#E2E8F0", lw=0.5, alpha=0.8)
    ax.legend(loc="upper center", ncol=3, columnspacing=0.45, handlelength=0.9, borderpad=0.15, fontsize=5.5)

    # ------------------------------------------------------------------
    # Panel e: Resolving ambiguous channel decompositions (Proposition 3)
    # ------------------------------------------------------------------
    ax = axes[2, 0]
    _tag(ax, "e")
    rec_grid = exp_c["recovery_grid"]
    n_obs_plot = [("160", PALETTE["navy"], "o"), ("40", PALETTE["teal"], "s"), ("12", PALETTE["amber"], "^")]
    sig_keys = sorted(rec_grid["40"].keys(), key=float)
    sig_vals = np.array([float(s) for s in sig_keys])

    for n_str, color, mk in n_obs_plot:
        emp = np.array([rec_grid[n_str][s]["empirical_bayes_acc"] for s in sig_keys])
        th = np.array([rec_grid[n_str][s]["exact_bayes_acc"] for s in sig_keys])
        ax.plot(sig_vals, th, color=color, lw=1.1, ls="-", alpha=0.8)
        ax.scatter(sig_vals, emp, color=color, marker=mk, s=15, zorder=4, label=rf"$N_{{\mathrm{{obs}}}}={n_str}$")

    ax.axhline(0.5, color=PALETTE["crimson"], ls="--", lw=1.0, label="Single source (50%)")
    ax.set_xscale("log")
    ax.set_xlabel(r"Observation noise SD $\sigma$")
    ax.set_ylabel("Channel-pairing accuracy")
    ax.set_title("Resolving ambiguous channels")
    ax.set_ylim(0.46, 1.05)
    ax.grid(axis="y", color="#E2E8F0", lw=0.5, alpha=0.8)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.02, 1.02),
        handlelength=1.2,
        borderpad=0.18,
        labelspacing=0.16,
        fontsize=5.9,
    )

    # ------------------------------------------------------------------
    # Panel f: Rank-one expressivity boundary (Proposition 4)
    # ------------------------------------------------------------------
    ax = axes[2, 1]
    _tag(ax, "f")
    by_r = exp_d["by_true_rank"]
    k_keys = ["1", "2", "4"]
    x_k = np.arange(len(k_keys))
    models_f = [
        ("memdyn_R3_Q1", r"MemDyn ($R{=}3,Q{=}1$)", PALETTE["crimson"], "o", "-"),
        ("memdyn_R6_Q1", r"Wide ($R{=}6,Q{=}1$)", PALETTE["amber"], "s", "--"),
        ("memdyn_R12_Q1", r"Wide ($R{=}12,Q{=}1$)", PALETTE["slate"], "^", ":"),
        ("memdyn_gen_R6_Q2", r"Gen. ($R{=}6,Q{=}2$)", PALETTE["teal"], "D", "-"),
        ("memdyn_gen_R6_Q4", r"Gen. ($R{=}6,Q{=}4$)", PALETTE["navy"], "v", "-"),
    ]
    ey1 = np.array([by_r[k]["eckart_young_rank1_floor"] for k in k_keys])
    ax.plot(x_k, ey1, color=PALETTE["ink"], ls="--", lw=1.1, label="Rank-1 lower bound")
    ax.fill_between(x_k, 0.0, ey1, color="#CBD5E1", alpha=0.32)

    for m_key, label, color, mk, ls in models_f:
        y = np.array([by_r[k]["models"][m_key]["rel_frob_err_mean"] for k in k_keys])
        se = np.array([by_r[k]["models"][m_key]["rel_frob_err_se"] for k in k_keys])
        ax.errorbar(x_k, y, yerr=se, color=color, marker=mk, ls=ls, lw=1.15, ms=3.4, capsize=1.6, label=label)

    ax.set_xticks(x_k)
    ax.set_xticklabels(["Rank 1", "Rank 2", "Rank 4"])
    ax.set_xlabel(r"True pairwise kernel rank $K_{\mathrm{true}}$")
    ax.set_ylabel(r"Mixed-prod. error $\|\hat{M}-M\|_F/\|M\|_F$")
    ax.set_title("Rank-one expressivity boundary")
    ax.set_ylim(-0.04, 1.48)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="y", color="#E2E8F0", lw=0.5, alpha=0.8)
    ax.legend(loc="upper center", ncol=2, columnspacing=0.5, handlelength=1.1, borderpad=0.15, labelspacing=0.15, fontsize=5.4)

    saved: list[Path] = []
    for folder in OUT_DIRS:
        folder.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            p = folder / f"{stem}.{ext}"
            fig.savefig(p, dpi=300 if ext == "png" else None)
            saved.append(p)
    plt.close(fig)
    return saved


def main() -> None:
    saved = build_figure()
    print(f"Saved {len(saved)} figure assets:")
    for p in saved:
        print(f"  {p}")


if __name__ == "__main__":
    main()
