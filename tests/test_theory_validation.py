"""Unit and reproducibility tests for the theory-validation experiments (A, B, C, D)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memdyn.theory_identifiability import (  # noqa: E402
    eckart_young_rank_k_relative_floor,
    feedback_hessian_pairwise_estimator,
    feedback_invert_slopes,
    finite_ko_equilibrium_regression,
    open_loop_pairwise_clamp_estimator,
    partner_pole_from_mean_residue,
    select_feedback_ridge_cv,
)


def _sha256_variants(path: Path) -> set[str]:
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    return {hashlib.sha256(lf).hexdigest(), hashlib.sha256(crlf).hexdigest()}


def test_feedback_slope_inversion_and_finite_ko_exact() -> None:
    rng = np.random.default_rng(42)
    n_genes, n_regs = 6, 4
    reg_idx = np.arange(n_regs)
    basal = np.array([1.1, 0.9, 1.2, 1.0])
    decay = np.array([0.7, 0.8, 0.6, 0.9, 0.75, 0.65])
    w_tot = rng.normal(0.0, 0.25, size=(n_regs, n_genes))
    for i in range(n_regs):
        w_tot[i, i] = 0.0
    k_true = w_tot.T / decay[:, None]
    c_mat = np.diag(basal)
    p_mat = np.eye(n_regs, n_genes)

    # Exact linear equilibrium slopes U = -(I - K P)^{-1} K C
    u_exact = -np.linalg.solve(np.eye(n_genes) - k_true @ p_mat, k_true @ c_mat)
    k_rec = feedback_invert_slopes(u_exact, reg_idx, basal, ridge=0.0)
    np.testing.assert_allclose(k_rec, k_true, atol=1e-12)

    # Replicate CV selects lambda=0 on noiseless replicates
    lam, k_cv = select_feedback_ridge_cv(u_exact, u_exact, reg_idx, basal)
    assert lam == 0.0
    np.testing.assert_allclose(k_cv, k_true, atol=1e-12)

    # Exact finite-KO regression recovers W_tot and Gamma jointly
    idx_i, idx_k = np.triu_indices(n_regs, k=1)
    gamma_true = rng.normal(0.0, 0.3, size=(len(idx_i), n_genes))
    ko_list = []
    y_list = []
    for i in range(n_regs):
        for amp in (0.4, 0.8):
            ko = np.zeros(n_regs)
            ko[i] = amp
            ko_list.append(ko)
    for i, k in zip(idx_i, idx_k, strict=True):
        ko = np.zeros(n_regs)
        ko[i] = 0.5
        ko[k] = 0.5
        ko_list.append(ko)
    ko_mat = np.stack(ko_list, axis=0)
    # Solve exact nonlinear equilibria y* = (a @ W_tot + (a_i a_k) @ Gamma) / decay
    from scipy.optimize import root

    for ko in ko_mat:
        def _res(y):
            a = np.tanh((1.0 - ko) * y[:n_regs] - ko * basal)
            return y - (a @ w_tot + (a[idx_i] * a[idx_k]) @ gamma_true) / decay
        y_list.append(root(_res, np.zeros(n_genes), tol=1e-13).x)
    y_eq = np.stack(y_list, axis=0)

    w_hat, g_hat = finite_ko_equilibrium_regression(
        y_eq, ko_mat, reg_idx, basal, decay, include_pairwise=True, ridge=0.0
    )
    assert g_hat is not None
    np.testing.assert_allclose(w_hat, w_tot, atol=1e-10)
    np.testing.assert_allclose(g_hat, gamma_true, atol=1e-9)


def test_open_loop_pairwise_clamp_and_channel_residue_and_eckart_young() -> None:
    decay = np.array([0.5, 1.2])
    w1 = np.array([0.4, -0.3])
    w2 = np.array([-0.2, 0.5])
    gam = np.array([0.9, -0.7])
    a, b = 0.6, 0.7
    y00 = np.zeros(2)
    ya0 = (a * w1) / decay
    y0b = (b * w2) / decay
    yab = (a * w1 + b * w2 + a * b * gam) / decay
    g_rec = open_loop_pairwise_clamp_estimator(yab, ya0, y0b, y00, a, b, decay)
    np.testing.assert_allclose(g_rec, gam, atol=1e-14)

    # Appendix A.9 exact channel pairing formula:
    # System A: (1,3) & (2,4) => rho(p=1) = 3/4 => q = 3
    # System B: (1,4) & (2,3) => rho(p=1) = 2/3 => q = 4
    assert abs(partner_pole_from_mean_residue(1.0, 0.75, n_channels=2) - 3.0) < 1e-14
    assert abs(partner_pole_from_mean_residue(1.0, 2.0 / 3.0, n_channels=2) - 4.0) < 1e-14

    # Eckart-Young rank-1 floor on 2x2 identity is 1 / sqrt(2)
    assert abs(eckart_young_rank_k_relative_floor(np.eye(2), 1) - (1.0 / np.sqrt(2.0))) < 1e-14
    assert eckart_young_rank_k_relative_floor(np.outer([1.0, 2.0], [3.0, -1.0]), 1) < 1e-14


def test_archived_theory_validation_results_when_present() -> None:
    res_root = ROOT / "results"

    # Experiment A
    a_dir = res_root / "feedback_identifiability"
    if (a_dir / "scores.json").exists():
        a_dat = json.loads((a_dir / "scores.json").read_text(encoding="utf-8"))
        assert a_dat["design_sha256"] in _sha256_variants(a_dir / "design_lock.json")
        sw70 = a_dat["sweep_feedback_strength"]["0.70"]
        assert sw70["feedback_regularized"]["ap"] > sw70["naive_equilibrium"]["ap"] + 0.25
        sw_hi = a_dat["sweep_measurement_noise"]["0.050"]
        assert sw_hi["feedback_regularized"]["rel_error"] < 0.5 * sw_hi["feedback_corrected"]["rel_error"]
        pw0 = a_dat["sweep_pairwise_recovery"]["0.000"]
        assert pw0["open_loop_clamp"]["ap"] > 0.999
        assert pw0["feedback_finite_regularized"]["ap"] > 0.999
        assert pw0["feedback_naive_double_ko"]["ap"] < 0.5

    # Experiment B
    b_dir = res_root / "yeast_asymmetry_control"
    if (b_dir / "scores.json").exists():
        b_dat = json.loads((b_dir / "scores.json").read_text(encoding="utf-8"))
        assert b_dat["design_sha256"] in _sha256_variants(b_dir / "design_lock.json")
        assert b_dat["summary"]["max_complementarity_H_deviation"] < 1e-6
        assert (
            b_dat["summary"]["pooled_6_promoter_mse"]["std_memory"]
            < b_dat["summary"]["pooled_6_promoter_mse"]["comp_memory_a0.8"]
        )

    # Experiment C
    c_dir = res_root / "channel_disambiguation"
    if (c_dir / "scores.json").exists():
        c_dat = json.loads((c_dir / "scores.json").read_text(encoding="utf-8"))
        assert c_dat["design_sha256"] in _sha256_variants(c_dir / "design_lock.json")
        assert c_dat["single_source_y_max_diff"] < 1e-11
        assert abs(c_dat["noiseless_residue_recovery_a"]["q_partner_for_p1"] - 3.0) < 1e-5
        assert abs(c_dat["noiseless_residue_recovery_b"]["q_partner_for_p1"] - 4.0) < 1e-5
        assert c_dat["recovery_grid"]["160"]["0.0050"]["empirical_bayes_acc"] > 0.85

    # Experiment D
    d_dir = res_root / "expressivity_rank_boundary"
    if (d_dir / "scores.json").exists():
        d_dat = json.loads((d_dir / "scores.json").read_text(encoding="utf-8"))
        assert d_dat["design_sha256"] in _sha256_variants(d_dir / "design_lock.json")
        r2 = d_dat["by_true_rank"]["2"]
        ey1_r2 = r2["eckart_young_rank1_floor"]
        assert r2["models"]["memdyn_R12_Q1"]["rel_frob_err_mean"] + 1e-4 >= ey1_r2
        assert r2["models"]["memdyn_R12_Q1"]["max_sigma2_over_sigma1"] < 1e-4
        assert r2["models"]["memdyn_gen_R6_Q2"]["rel_frob_err_mean"] < 0.3 * ey1_r2

        r4 = d_dat["by_true_rank"]["4"]
        ey1_r4 = r4["eckart_young_rank1_floor"]
        ey2_r4 = r4["eckart_young_rank2_floor"]
        assert r4["models"]["memdyn_R12_Q1"]["rel_frob_err_mean"] + 1e-4 >= ey1_r4
        assert r4["models"]["memdyn_R12_Q1"]["max_sigma2_over_sigma1"] < 1e-4
        assert r4["models"]["memdyn_gen_R6_Q2"]["rel_frob_err_mean"] + 1e-4 >= ey2_r4
        assert r4["models"]["memdyn_gen_R6_Q4"]["rel_frob_err_mean"] < ey2_r4
        assert r4["models"]["memdyn_gen_R6_Q4"]["best_numerical_rank"] == 4
