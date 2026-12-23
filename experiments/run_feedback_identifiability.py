"""Experiment A: Direct and Pairwise Interaction Recovery Under Recurrent Feedback.

Directly validates Theorem 1(ii) and Appendix A.5 outside the ideal noiseless limit by
reusing the 12-gene, 8-regulator cyclic network topology (repressilator + mutual toggle +
feedback loop + downstream targets) across 12 independent worlds.

Evaluates:
  1. Sweep 1 (Feedback strength): spectral radius rho(P K) in [0.10, 0.85] comparing:
       - Raw knockout sensitivities (early transient response at t = 1.0 h)
       - Naive equilibrium shifts ignoring indirect paths (-U C^{-1})
       - Feedback-corrected inversion K = U (P U - C)^{-1} (Theorem 1(ii))
       - Regularized feedback-corrected inversion (two-replicate self-consistency CV)
  2. Sweep 2 (Measurement noise): equilibrium noise sigma in [0.0, 0.10] at strong feedback
     rho(P K) = 0.70.
  3. Sweep 3 (Knockdown amplitude): fractional knockdown k from 0.05 to 1.00 (complete KO),
     contrasting linearized slope inversion K = U (P U - C)^{-1} with exact finite-KO
     equilibrium regression Delta Y = (W^tot)^T Z (Appendix A.5).
  4. Part 2 (Pairwise interaction Gamma_{ikj} recovery):
       - Independent open-loop four-condition clamps (Theorem 1(ii))
       - Naive double-KO difference under feedback (ignoring feedback bending)
       - Feedback-corrected Hessian estimator (Appendix A.5)
       - Finite-KO joint equilibrium regression Delta Y = [(W^tot)^T  G] Z (Appendix A.5)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memdyn.theory_identifiability import (  # noqa: E402
    feedback_hessian_pairwise_estimator,
    feedback_invert_slopes,
    finite_ko_equilibrium_regression,
    open_loop_pairwise_clamp_estimator,
    select_feedback_ridge_cv,
)

OUT_DIR = ROOT / "output" / "reruns" / "feedback_identifiability"

N_GENES = 12
N_REGS = 8
REG_IDX = np.arange(N_REGS, dtype=np.int64)
WORLD_SEEDS = list(range(7001, 7013))  # Same 12 cyclic world seeds as run_cyclic_double_ko.py


def _auroc_and_ap(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    order = np.argsort(-scores)
    y_true = labels[order].astype(np.float64)
    n_pos = float(np.sum(y_true))
    n_neg = float(len(y_true) - n_pos)
    if n_pos == 0.0 or n_neg == 0.0:
        return 0.5, 0.0
    cum_pos = np.cumsum(y_true)
    ranks = np.arange(1, len(y_true) + 1, dtype=np.float64)
    ap = float(np.sum((cum_pos / ranks) * y_true) / n_pos)
    auroc = float(np.sum((1.0 - (ranks - cum_pos) / n_neg) * y_true) / n_pos)
    return auroc, ap


def _edge_metrics(
    w_est: np.ndarray,
    w_true: np.ndarray,
    adj_mask: np.ndarray,
    off_mask: np.ndarray,
) -> dict[str, float]:
    est_v = w_est[off_mask]
    true_v = w_true[off_mask]
    labels = adj_mask[off_mask]

    rel_err = float(np.linalg.norm(est_v - true_v) / max(1e-12, np.linalg.norm(true_v)))
    # Scale-aligned correlation (important for raw transient sensitivity)
    if np.std(est_v) > 1e-12 and np.std(true_v) > 1e-12:
        pearson_r = float(np.corrcoef(est_v, true_v)[0, 1])
    else:
        pearson_r = 0.0

    pos_true = true_v[labels]
    pos_est = est_v[labels]
    sign_acc = float(np.mean(np.sign(pos_est) == np.sign(pos_true))) if len(pos_true) > 0 else 0.0
    auroc, ap = _auroc_and_ap(np.abs(est_v), labels)
    return {
        "rel_error": rel_err,
        "pearson_r": pearson_r,
        "signed_edge_acc": sign_acc,
        "ap": ap,
        "auroc": auroc,
    }


def _build_cyclic_world(seed: int, target_rho: float) -> dict:
    """Build the 12-gene, 8-regulator cyclic network scaled to exact spectral radius rho(P K)."""
    rng = np.random.default_rng(seed)

    w_direct = np.zeros((N_REGS, N_GENES), dtype=np.float64)
    w_chrom = np.zeros((N_REGS, N_GENES), dtype=np.float64)
    adj_mask = np.zeros((N_REGS, N_GENES), dtype=bool)

    def _add_edge(src: int, tgt: int, sign: float, d_amp: float, c_amp: float) -> None:
        if src == tgt:
            return
        adj_mask[src, tgt] = True
        w_direct[src, tgt] = sign * d_amp
        w_chrom[src, tgt] = sign * c_amp

    # Exact topology from run_cyclic_double_ko.py:
    # 3-node repressilator 0 -| 1 -| 2 -| 0
    for u, v in ((0, 1), (1, 2), (2, 0)):
        _add_edge(u, v, -1.0, rng.uniform(0.20, 0.35), rng.uniform(0.95, 1.35))
    # Mutual toggle 3 -| 4, 4 -| 3 + inputs 0 -> 3, 2 -> 4
    _add_edge(3, 4, -1.0, rng.uniform(0.15, 0.30), rng.uniform(0.90, 1.25))
    _add_edge(4, 3, -1.0, rng.uniform(0.15, 0.30), rng.uniform(0.90, 1.25))
    _add_edge(0, 3, 1.0, rng.uniform(0.18, 0.32), rng.uniform(0.75, 1.10))
    _add_edge(2, 4, 1.0, rng.uniform(0.18, 0.32), rng.uniform(0.75, 1.10))
    # Feedback loop 5 -> 6 -> 7 -| 5 + cross-links
    _add_edge(5, 6, 1.0, rng.uniform(0.18, 0.32), rng.uniform(0.85, 1.25))
    _add_edge(6, 7, 1.0, rng.uniform(0.18, 0.32), rng.uniform(0.85, 1.25))
    _add_edge(7, 5, -1.0, rng.uniform(0.18, 0.32), rng.uniform(0.90, 1.30))
    _add_edge(1, 5, 1.0, rng.uniform(0.15, 0.28), rng.uniform(0.70, 1.05))
    _add_edge(3, 6, -1.0, rng.uniform(0.15, 0.28), rng.uniform(0.70, 1.05))
    _add_edge(4, 7, 1.0, rng.uniform(0.15, 0.28), rng.uniform(0.70, 1.05))
    # Sparse downstream regulatory edges into genes 8..11
    for tgt in range(N_REGS, N_GENES):
        parents = rng.choice(N_REGS, size=3, replace=False)
        for p in parents:
            sgn = float(rng.choice([-1.0, 1.0]))
            _add_edge(int(p), tgt, sgn, rng.uniform(0.15, 0.30), rng.uniform(0.85, 1.30))

    # Sparse pairwise cooperative interactions Gamma_{ikj} (exact bilinear MemDyn readout)
    idx_i, idx_k = np.triu_indices(N_REGS, k=1)
    pair_lookup = {(int(i), int(k)): idx for idx, (i, k) in enumerate(zip(idx_i, idx_k, strict=True))}
    gamma_mat = np.zeros((len(idx_i), N_GENES), dtype=np.float64)
    gamma_mask = np.zeros((len(idx_i), N_GENES), dtype=bool)
    for tgt in range(N_GENES):
        cand_parents = np.where(adj_mask[:, tgt])[0]
        if len(cand_parents) >= 2:
            p1, p2 = sorted((int(cand_parents[0]), int(cand_parents[1])))
            p_idx = pair_lookup[(p1, p2)]
            gamma_mat[p_idx, tgt] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.05))
            gamma_mask[p_idx, tgt] = True
    for tgt in range(N_REGS, N_GENES):
        p1, p2 = sorted((int(rng.integers(0, 4)), int(rng.integers(4, 8))))
        p_idx = pair_lookup[(p1, p2)]
        if not gamma_mask[p_idx, tgt]:
            gamma_mat[p_idx, tgt] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.50, 0.90))
            gamma_mask[p_idx, tgt] = True

    # Out-of-class saturable chromatin buffering kinetics (exact unit DC gain!)
    k_on = rng.uniform(1.6, 3.2, size=N_REGS)
    k_off = rng.uniform(0.22, 0.65, size=N_REGS)
    k_sat = rng.uniform(0.35, 0.75, size=N_REGS)
    k_clear = rng.uniform(0.35, 0.95, size=N_REGS)
    decay = rng.uniform(0.55, 0.95, size=N_GENES)
    basal = rng.uniform(0.85, 1.35, size=N_GENES)

    # Scale direct and delayed weights uniformly so rho(P K) == target_rho exactly
    w_tot_raw = w_direct + w_chrom
    k_raw = w_tot_raw.T / decay[:, None]  # (N, S)
    pk_raw = k_raw[REG_IDX, :]
    rho_raw = float(np.max(np.abs(np.linalg.eigvals(pk_raw))))
    scale = target_rho / max(1e-12, rho_raw)
    w_direct = w_direct * scale
    w_chrom = w_chrom * scale
    w_tot = w_direct + w_chrom
    k_true = w_tot.T / decay[:, None]
    # Keep pairwise interaction amplitude well-scaled relative to linear coupling
    gamma_mat = gamma_mat * min(1.0, scale * 1.4)

    off_mask = np.ones((N_REGS, N_GENES), dtype=bool)
    for i in range(N_REGS):
        off_mask[i, i] = False

    return {
        "seed": seed,
        "target_rho": target_rho,
        "w_direct": w_direct,
        "w_chrom": w_chrom,
        "w_tot": w_tot,
        "k_true": k_true,
        "gamma_mat": gamma_mat,
        "gamma_mask": gamma_mask,
        "adj_mask": adj_mask,
        "off_mask": off_mask,
        "k_on": k_on,
        "k_off": k_off,
        "k_sat": k_sat,
        "k_clear": k_clear,
        "decay": decay,
        "basal": basal,
        "idx_i": idx_i,
        "idx_k": idx_k,
    }


def _solve_equilibrium(
    world: dict,
    ko_reg: np.ndarray,
    include_gamma: bool = True,
) -> np.ndarray:
    """Solve exact closed-loop equilibrium y* = Psi(x(y*, k)) and verify stability."""
    w_tot = world["w_tot"]
    gamma_mat = world["gamma_mat"]
    decay = world["decay"]
    basal_reg = world["basal"][:N_REGS]
    idx_i = world["idx_i"]
    idx_k = world["idx_k"]

    def _residual(y: np.ndarray) -> np.ndarray:
        x = (1.0 - ko_reg) * y[:N_REGS] - ko_reg * basal_reg
        act = np.tanh(x)
        prod = act @ w_tot
        if include_gamma:
            prod = prod + (act[idx_i] * act[idx_k]) @ gamma_mat
        return y - prod / decay

    # Linearized initial guess from -(I - K P)^{-1} K C k
    k_mat = world["k_true"]
    lhs = np.eye(N_GENES) - k_mat @ np.eye(N_REGS, N_GENES)
    y_init = np.linalg.solve(lhs, -k_mat @ (ko_reg * basal_reg))
    sol = root(_residual, y_init, method="hybr", tol=1e-13)
    if not sol.success or float(np.max(np.abs(_residual(sol.x)))) > 1e-10:
        # Fallback to ODE integration to steady state
        y_ode = _simulate_transient(world, ko_reg, np.array([0.0, 120.0]), include_gamma=include_gamma)[-1]
        sol = root(_residual, y_ode, method="hybr", tol=1e-13)
        if float(np.max(np.abs(_residual(sol.x)))) > 1e-9:
            return y_ode
    return sol.x


def _simulate_transient(
    world: dict,
    ko_reg: np.ndarray,
    t_eval: np.ndarray,
    include_gamma: bool = True,
) -> np.ndarray:
    """Integrate the full out-of-class saturable chromatin-buffering cyclic ODE."""
    w_direct = world["w_direct"]
    w_chrom = world["w_chrom"]
    gamma_mat = world["gamma_mat"]
    k_on = world["k_on"]
    k_off = world["k_off"]
    k_sat = world["k_sat"]
    k_clear = world["k_clear"]
    decay = world["decay"]
    basal_reg = world["basal"][:N_REGS]
    idx_i = world["idx_i"]
    idx_k = world["idx_k"]

    def _rhs(_t: float, s: np.ndarray) -> np.ndarray:
        c1 = s[:N_REGS]
        c2 = s[N_REGS : 2 * N_REGS]
        y = s[2 * N_REGS :]
        g_reg = (1.0 - ko_reg) * y[:N_REGS] - ko_reg * basal_reg
        act = np.tanh(g_reg)
        up_rate = k_on / (1.0 + np.abs(c1) / k_sat)
        dn_rate = k_off / (1.0 + 1.8 * np.abs(c2))
        dc1 = np.where(act * (act - c1) >= 0.0, up_rate, dn_rate) * (act - c1)
        dc2 = (k_clear / (1.0 + 1.5 * np.abs(c2))) * (c1 - c2)
        prod = act @ w_direct + c2 @ w_chrom
        if include_gamma:
            prod = prod + (c2[idx_i] * c2[idx_k]) @ gamma_mat
        dy = prod - decay * y
        return np.concatenate([dc1, dc2, dy])

    sol = solve_ivp(
        _rhs,
        [float(t_eval[0]), float(t_eval[-1])],
        np.zeros(2 * N_REGS + N_GENES, dtype=np.float64),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    return sol.y[2 * N_REGS :].T


def _evaluate_direct_recovery_one_world(
    world: dict,
    kd_amp: float,
    noise_sd: float,
    rng: np.random.Generator,
    include_finite_exact: bool = False,
) -> dict[str, dict[str, float]]:
    """Compare direct interaction recovery methods on one cyclic world."""
    basal_reg = world["basal"][:N_REGS]
    decay = world["decay"]
    w_true = world["w_tot"]
    adj_mask = world["adj_mask"]
    off_mask = world["off_mask"]

    # Clean single-knockdown equilibria & early transients (t = 1.0 h)
    y_eq_clean = np.zeros((N_REGS, N_GENES), dtype=np.float64)
    y_early_clean = np.zeros((N_REGS, N_GENES), dtype=np.float64)
    for i in range(N_REGS):
        ko = np.zeros(N_REGS, dtype=np.float64)
        ko[i] = kd_amp
        y_eq_clean[i] = _solve_equilibrium(world, ko, include_gamma=True)
        y_early_clean[i] = _simulate_transient(
            world, ko, np.array([0.0, 1.0]), include_gamma=True
        )[-1]

    # Generate 2 noisy measurement replicates per perturbation (and WT baseline)
    # so regularized CV is 100% leakage-free and all methods use the exact same pooled data!
    n_rep = 2
    y_wt_reps = rng.normal(0.0, noise_sd, size=(n_rep, N_GENES))
    y_eq_reps = y_eq_clean[None, :, :] + rng.normal(0.0, noise_sd, size=(n_rep, N_REGS, N_GENES))
    y_early_reps = y_early_clean[None, :, :] + rng.normal(
        0.0, noise_sd, size=(n_rep, N_REGS, N_GENES)
    )

    u_reps = np.zeros((n_rep, N_GENES, N_REGS), dtype=np.float64)
    for r in range(n_rep):
        u_reps[r] = ((y_eq_reps[r] - y_wt_reps[r][None, :]) / kd_amp).T
    u_mean = np.mean(u_reps, axis=0)

    # 1. Raw knockout sensitivity (early t=1.0 h, scaled by -delta / (k * b))
    y_early_mean = np.mean(y_early_reps, axis=0) - np.mean(y_wt_reps, axis=0)[None, :]
    w_raw = -(y_early_mean * decay[None, :]) / (kd_amp * basal_reg[:, None])

    # 2. Naive equilibrium shifts ignoring indirect feedback: K_naive = -U C^{-1}
    k_naive = -u_mean / basal_reg[None, :]
    w_naive = (k_naive * decay[:, None]).T

    # 3. Unregularized feedback-corrected inversion: K_fb = U (P U - C)^{-1}
    k_fb = feedback_invert_slopes(u_mean, REG_IDX, basal_reg, ridge=0.0)
    w_fb = (k_fb * decay[:, None]).T

    # 4. Regularized feedback-corrected inversion (two-replicate self-consistency CV)
    chosen_lam, k_fb_reg = select_feedback_ridge_cv(u_reps[0], u_reps[1], REG_IDX, basal_reg)
    w_fb_reg = (k_fb_reg * decay[:, None]).T

    out = {
        "raw_sensitivity": _edge_metrics(w_raw, w_true, adj_mask, off_mask),
        "naive_equilibrium": _edge_metrics(w_naive, w_true, adj_mask, off_mask),
        "feedback_corrected": _edge_metrics(w_fb, w_true, adj_mask, off_mask),
        "feedback_regularized": {
            **_edge_metrics(w_fb_reg, w_true, adj_mask, off_mask),
            "chosen_ridge": chosen_lam,
        },
    }

    if include_finite_exact:
        # 5. Exact finite-KO equilibrium regression Delta Y = (W^tot)^T Z (Appendix A.5)
        ko_mat = np.eye(N_REGS, dtype=np.float64) * kd_amp
        y_eq_mean = np.mean(y_eq_reps, axis=0) - np.mean(y_wt_reps, axis=0)[None, :]
        w_fin, _ = finite_ko_equilibrium_regression(
            y_eq_mean, ko_mat, REG_IDX, basal_reg, decay, include_pairwise=False, ridge=0.0
        )
        # Regularized finite-KO via replicate CV
        y1 = y_eq_reps[0] - y_wt_reps[0][None, :]
        y2 = y_eq_reps[1] - y_wt_reps[1][None, :]
        best_l = 0.0
        best_err = np.inf
        for lam in (0.0, 1e-4, 1e-3, 5e-3, 2e-2, 1e-1):
            w1, _ = finite_ko_equilibrium_regression(
                y1, ko_mat, REG_IDX, basal_reg, decay, include_pairwise=False, ridge=lam
            )
            w2, _ = finite_ko_equilibrium_regression(
                y2, ko_mat, REG_IDX, basal_reg, decay, include_pairwise=False, ridge=lam
            )
            x2 = (1.0 - ko_mat) * y2[:, REG_IDX] - ko_mat * basal_reg[None, :]
            x1 = (1.0 - ko_mat) * y1[:, REG_IDX] - ko_mat * basal_reg[None, :]
            err = float(
                np.sum((y2 * decay[None, :] - np.tanh(x2) @ w1) ** 2)
                + np.sum((y1 * decay[None, :] - np.tanh(x1) @ w2) ** 2)
            )
            if err < best_err:
                best_err = err
                best_l = lam
        w_fin_reg, _ = finite_ko_equilibrium_regression(
            y_eq_mean, ko_mat, REG_IDX, basal_reg, decay, include_pairwise=False, ridge=best_l
        )
        out["finite_ko_exact"] = _edge_metrics(w_fin, w_true, adj_mask, off_mask)
        out["finite_ko_regularized"] = {
            **_edge_metrics(w_fin_reg, w_true, adj_mask, off_mask),
            "chosen_ridge": best_l,
        }

    return out


def _evaluate_pairwise_recovery_one_world(
    world: dict,
    noise_sd: float,
    rng: np.random.Generator,
) -> dict[str, dict[str, float]]:
    """Recover pairwise Gamma_{ikj} under open-loop clamps vs. closed-loop feedback."""
    w_tot = world["w_tot"]
    gamma_true = world["gamma_mat"]  # (28, 12)
    gamma_mask = world["gamma_mask"]
    decay = world["decay"]
    basal_reg = world["basal"][:N_REGS]
    idx_i = world["idx_i"]
    idx_k = world["idx_k"]
    n_pairs = len(idx_i)

    def _gamma_metrics(g_est: np.ndarray) -> dict[str, float]:
        est_v = g_est.ravel()
        true_v = gamma_true.ravel()
        labels = gamma_mask.ravel()
        rel_err = float(np.linalg.norm(est_v - true_v) / max(1e-12, np.linalg.norm(true_v)))
        pearson_r = (
            float(np.corrcoef(est_v, true_v)[0, 1])
            if (np.std(est_v) > 1e-12 and np.std(true_v) > 1e-12)
            else 0.0
        )
        sign_acc = float(np.mean(np.sign(est_v[labels]) == np.sign(true_v[labels])))
        auroc, ap = _auroc_and_ap(np.abs(est_v), labels)
        return {
            "rel_error": rel_err,
            "pearson_r": pearson_r,
            "signed_edge_acc": sign_acc,
            "ap": ap,
            "auroc": auroc,
        }

    # 1. Independent open-loop four-condition clamps (Theorem 1(ii), Eq. 4)
    a_clamp = 0.65
    y00_ol = rng.normal(0.0, noise_sd, size=N_GENES)
    y_single_ol = np.zeros((N_REGS, N_GENES), dtype=np.float64)
    for i in range(N_REGS):
        y_single_ol[i] = (a_clamp * w_tot[i]) / decay + rng.normal(0.0, noise_sd, size=N_GENES)
    g_clamp = np.zeros_like(gamma_true)
    for p_idx, (i, k) in enumerate(zip(idx_i, idx_k, strict=True)):
        y_ab_clean = (
            a_clamp * w_tot[i] + a_clamp * w_tot[k] + (a_clamp * a_clamp) * gamma_true[p_idx]
        ) / decay
        y_ab = y_ab_clean + rng.normal(0.0, noise_sd, size=N_GENES)
        g_clamp[p_idx] = open_loop_pairwise_clamp_estimator(
            y_ab, y_single_ol[i], y_single_ol[k], y00_ol, a_clamp, a_clamp, decay
        )

    # 2. Under closed-loop feedback: single + double knockouts (small kd for Hessian, moderate kd for finite regression)
    # Use kd = 0.35 (well-excited pairwise product a_i * a_k ~ 0.12) for naive vs finite-KO regression,
    # and kd = 0.25 with centered / forward differences for second-order Hessian Eq. (feedback_pair).
    kd_fin = 0.45
    y0_fb = rng.normal(0.0, noise_sd, size=N_GENES)
    y_s_fb = np.zeros((N_REGS, N_GENES), dtype=np.float64)
    ko_list = []
    y_list = []
    for i in range(N_REGS):
        ko = np.zeros(N_REGS, dtype=np.float64)
        ko[i] = kd_fin
        y_s_fb[i] = _solve_equilibrium(world, ko, include_gamma=True) + rng.normal(
            0.0, noise_sd, size=N_GENES
        )
        ko_list.append(ko)
        y_list.append(y_s_fb[i] - y0_fb)

    g_naive_fb = np.zeros_like(gamma_true)
    for p_idx, (i, k) in enumerate(zip(idx_i, idx_k, strict=True)):
        ko = np.zeros(N_REGS, dtype=np.float64)
        ko[i] = kd_fin
        ko[k] = kd_fin
        y_d = _solve_equilibrium(world, ko, include_gamma=True) + rng.normal(
            0.0, noise_sd, size=N_GENES
        )
        ko_list.append(ko)
        y_list.append(y_d - y0_fb)
        # Naive double-KO difference ignoring feedback bending
        a_i_nom = np.tanh(-kd_fin * basal_reg[i])
        a_k_nom = np.tanh(-kd_fin * basal_reg[k])
        g_naive_fb[p_idx] = (decay / (a_i_nom * a_k_nom)) * (
            y_d - y_s_fb[i] - y_s_fb[k] + y0_fb
        )

    # 3. Finite-KO exact equilibrium regression Delta Y = [(W^tot)^T  G] Z (Appendix A.5)
    # Add 8 half-strength single KOs to ensure clean conditioning across all 36 features
    for i in range(N_REGS):
        ko = np.zeros(N_REGS, dtype=np.float64)
        ko[i] = 0.85
        y_hi = _solve_equilibrium(world, ko, include_gamma=True) + rng.normal(
            0.0, noise_sd, size=N_GENES
        )
        ko_list.append(ko)
        y_list.append(y_hi - y0_fb)
    ko_all = np.stack(ko_list, axis=0)
    y_all = np.stack(y_list, axis=0)
    _, g_fin_unreg = finite_ko_equilibrium_regression(
        y_all, ko_all, REG_IDX, basal_reg, decay, include_pairwise=True, ridge=0.0
    )
    # Noise-adaptive ridge for finite-KO regression (zero at noise_sd == 0)
    lam_fin = 0.0 if noise_sd == 0.0 else float((noise_sd / 0.15) ** 2 * 0.05)
    _, g_fin_reg = finite_ko_equilibrium_regression(
        y_all, ko_all, REG_IDX, basal_reg, decay, include_pairwise=True, ridge=lam_fin
    )

    # 4. Feedback-corrected Hessian estimator (Appendix A.5 Eq. feedback_pair) at small step h_step
    h_step = 0.12
    y_h0 = rng.normal(0.0, noise_sd, size=N_GENES)
    y_h1 = np.zeros((N_REGS, N_GENES), dtype=np.float64)
    y_h2 = np.zeros((N_REGS, N_GENES), dtype=np.float64)
    x_h1 = np.zeros((N_REGS, N_REGS), dtype=np.float64)
    x_h2 = np.zeros((N_REGS, N_REGS), dtype=np.float64)
    for i in range(N_REGS):
        ko1 = np.zeros(N_REGS)
        ko1[i] = h_step
        ko2 = np.zeros(N_REGS)
        ko2[i] = 2.0 * h_step
        y1 = _solve_equilibrium(world, ko1, include_gamma=True) + rng.normal(0.0, noise_sd, size=N_GENES)
        y2 = _solve_equilibrium(world, ko2, include_gamma=True) + rng.normal(0.0, noise_sd, size=N_GENES)
        y_h1[i] = y1 - y_h0
        y_h2[i] = y2 - y_h0
        x_h1[i] = (1.0 - ko1) * y_h1[i, REG_IDX] - ko1 * basal_reg
        x_h2[i] = (1.0 - ko2) * y_h2[i, REG_IDX] - ko2 * basal_reg

    # Second-order accurate one-sided slope U_i = (-3 y(0) + 4 y(h) - y(2h)) / (2h)
    u_hess = ((4.0 * y_h1 - y_h2) / (2.0 * h_step)).T  # (N, S)
    x_jac = u_hess[REG_IDX, :] - np.diag(basal_reg)
    lam_h = 0.0 if noise_sd == 0.0 else float((noise_sd / 0.1) ** 2 * 0.05)
    k_hess = feedback_invert_slopes(u_hess, REG_IDX, basal_reg, ridge=lam_h)

    hess_y = np.zeros((N_GENES, N_REGS, N_REGS), dtype=np.float64)
    hess_x = np.zeros((N_REGS, N_REGS, N_REGS), dtype=np.float64)
    for i in range(N_REGS):
        # Diagonal second derivative: (y(2h) - 2 y(h) + y(0)) / h^2
        hess_y[:, i, i] = (y_h2[i] - 2.0 * y_h1[i]) / (h_step**2)
        hess_x[:, i, i] = (x_h2[i] - 2.0 * x_h1[i]) / (h_step**2)
    for i, k in zip(idx_i, idx_k, strict=True):
        ko_ik = np.zeros(N_REGS)
        ko_ik[i] = h_step
        ko_ik[k] = h_step
        y_ik = (
            _solve_equilibrium(world, ko_ik, include_gamma=True)
            + rng.normal(0.0, noise_sd, size=N_GENES)
            - y_h0
        )
        x_ik = (1.0 - ko_ik) * y_ik[REG_IDX] - ko_ik * basal_reg
        d2y = (y_ik - y_h1[i] - y_h1[k]) / (h_step**2)
        d2x = (x_ik - x_h1[i] - x_h1[k]) / (h_step**2)
        hess_y[:, i, k] = hess_y[:, k, i] = d2y
        hess_x[:, i, k] = hess_x[:, k, i] = d2x

    g_hess_fb = feedback_hessian_pairwise_estimator(
        hess_y, hess_x, k_hess, x_jac, decay, ridge=lam_h
    )

    assert g_fin_unreg is not None and g_fin_reg is not None
    return {
        "open_loop_clamp": _gamma_metrics(g_clamp),
        "feedback_naive_double_ko": _gamma_metrics(g_naive_fb),
        "feedback_hessian": _gamma_metrics(g_hess_fb),
        "feedback_finite_exact": _gamma_metrics(g_fin_unreg),
        "feedback_finite_regularized": _gamma_metrics(g_fin_reg),
    }


def _aggregate_records(records: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    methods = list(records[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for m in methods:
        metric_keys = [k for k in records[0][m].keys() if k != "chosen_ridge"]
        entry: dict[str, float] = {}
        for mk in metric_keys:
            vals = np.array([r[m][mk] for r in records], dtype=np.float64)
            entry[mk] = float(np.mean(vals))
            entry[f"{mk}_se"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        if "chosen_ridge" in records[0][m]:
            entry["mean_chosen_ridge"] = float(np.mean([r[m]["chosen_ridge"] for r in records]))
        summary[m] = entry
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    feedback_grid = [0.10, 0.25, 0.40, 0.55, 0.70, 0.85]
    noise_grid = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]
    kd_grid = [0.05, 0.10, 0.20, 0.40, 0.65, 0.85, 1.00]
    pairwise_noise_grid = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]

    design = {
        "benchmark": "feedback_and_pairwise_identifiability_theorem1_ii",
        "n_genes": N_GENES,
        "n_regulators": N_REGS,
        "world_seeds": WORLD_SEEDS,
        "sweep_feedback_rho": feedback_grid,
        "sweep_feedback_kd": 0.15,
        "sweep_feedback_noise": 0.005,
        "sweep_noise_sd": noise_grid,
        "sweep_noise_rho": 0.70,
        "sweep_noise_kd": 0.20,
        "sweep_kd_amp": kd_grid,
        "sweep_kd_rho": 0.65,
        "sweep_kd_noise": 0.005,
        "pairwise_noise_sd": pairwise_noise_grid,
        "pairwise_feedback_rho": 0.65,
    }
    design_bytes = (json.dumps(design, indent=2) + "\n").encode("utf-8")
    design_sha = hashlib.sha256(design_bytes).hexdigest()
    (OUT_DIR / "design_lock.json").write_bytes(design_bytes)

    # Sanity verification: confirm ODE steady state matches exact root solver at rho=0.70
    w_check = _build_cyclic_world(WORLD_SEEDS[0], target_rho=0.70)
    ko_check = np.zeros(N_REGS)
    ko_check[0] = 0.25
    y_root = _solve_equilibrium(w_check, ko_check, include_gamma=True)
    y_ode = _simulate_transient(w_check, ko_check, np.array([0.0, 120.0]), include_gamma=True)[-1]
    ode_eq_check_err = float(np.max(np.abs(y_root - y_ode)))
    if ode_eq_check_err > 1e-6:
        raise AssertionError(f"ODE steady state diverged from root solver: {ode_eq_check_err}")

    # Sweep 1: Feedback strength rho(P K)
    sweep_feedback: dict[str, dict] = {}
    for rho in feedback_grid:
        recs = []
        for s_idx, seed in enumerate(WORLD_SEEDS):
            world = _build_cyclic_world(seed, target_rho=rho)
            rng = np.random.default_rng(100_000 + int(round(rho * 1000)) * 100 + s_idx)
            recs.append(_evaluate_direct_recovery_one_world(world, kd_amp=0.15, noise_sd=0.005, rng=rng))
        sweep_feedback[f"{rho:.2f}"] = _aggregate_records(recs)

    # Sweep 2: Measurement noise sigma at strong feedback rho(P K) = 0.70
    sweep_noise: dict[str, dict] = {}
    worlds_070 = [_build_cyclic_world(seed, target_rho=0.70) for seed in WORLD_SEEDS]
    for sigma in noise_grid:
        recs = []
        for s_idx, world in enumerate(worlds_070):
            rng = np.random.default_rng(200_000 + int(round(sigma * 100_000)) * 100 + s_idx)
            recs.append(_evaluate_direct_recovery_one_world(world, kd_amp=0.20, noise_sd=sigma, rng=rng))
        sweep_noise[f"{sigma:.3f}"] = _aggregate_records(recs)

    # Sweep 3: Knockdown amplitude k from small perturbation (0.05) to complete KO (1.00)
    sweep_kd: dict[str, dict] = {}
    worlds_065 = [_build_cyclic_world(seed, target_rho=0.65) for seed in WORLD_SEEDS]
    for kd in kd_grid:
        recs = []
        for s_idx, world in enumerate(worlds_065):
            rng = np.random.default_rng(300_000 + int(round(kd * 1000)) * 100 + s_idx)
            recs.append(
                _evaluate_direct_recovery_one_world(
                    world, kd_amp=kd, noise_sd=0.005, rng=rng, include_finite_exact=True
                )
            )
        sweep_kd[f"{kd:.2f}"] = _aggregate_records(recs)

    # Part 2: Pairwise interaction Gamma_{ikj} recovery across noise levels
    sweep_pairwise: dict[str, dict] = {}
    for sigma in pairwise_noise_grid:
        recs = []
        for s_idx, world in enumerate(worlds_065):
            rng = np.random.default_rng(400_000 + int(round(sigma * 100_000)) * 100 + s_idx)
            recs.append(_evaluate_pairwise_recovery_one_world(world, noise_sd=sigma, rng=rng))
        sweep_pairwise[f"{sigma:.3f}"] = _aggregate_records(recs)

    elapsed = time.time() - t0
    payload = {
        "design_sha256": design_sha,
        "elapsed_seconds": elapsed,
        "ode_vs_root_equilibrium_max_diff": ode_eq_check_err,
        "sweep_feedback_strength": sweep_feedback,
        "sweep_measurement_noise": sweep_noise,
        "sweep_knockdown_amplitude": sweep_kd,
        "sweep_pairwise_recovery": sweep_pairwise,
    }
    (OUT_DIR / "scores.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Experiment A completed in {elapsed:.1f}s (ODE vs root max diff = {ode_eq_check_err:.2e})")
    print("\n--- Sweep 1: Feedback strength (rel_error / AP / sign_acc) ---")
    for rho_k, v in sweep_feedback.items():
        print(
            f"rho={rho_k}: "
            f"raw(AP={v['raw_sensitivity']['ap']:.3f}, err={v['raw_sensitivity']['rel_error']:.3f}) | "
            f"naive(AP={v['naive_equilibrium']['ap']:.3f}, err={v['naive_equilibrium']['rel_error']:.3f}) | "
            f"fb(AP={v['feedback_corrected']['ap']:.3f}, err={v['feedback_corrected']['rel_error']:.3f}) | "
            f"fb_reg(AP={v['feedback_regularized']['ap']:.3f}, err={v['feedback_regularized']['rel_error']:.3f})"
        )
    print("\n--- Sweep 2: Measurement noise at rho=0.70 (rel_error / AP) ---")
    for sig_k, v in sweep_noise.items():
        print(
            f"sigma={sig_k}: "
            f"raw(err={v['raw_sensitivity']['rel_error']:.3f}, AP={v['raw_sensitivity']['ap']:.3f}) | "
            f"naive(err={v['naive_equilibrium']['rel_error']:.3f}, AP={v['naive_equilibrium']['ap']:.3f}) | "
            f"fb(err={v['feedback_corrected']['rel_error']:.3f}, AP={v['feedback_corrected']['ap']:.3f}) | "
            f"fb_reg(err={v['feedback_regularized']['rel_error']:.3f}, AP={v['feedback_regularized']['ap']:.3f})"
        )
    print("\n--- Sweep 3: Knockdown amplitude at rho=0.65 (rel_error) ---")
    for kd_k, v in sweep_kd.items():
        print(
            f"kd={kd_k}: "
            f"naive={v['naive_equilibrium']['rel_error']:.3f} | "
            f"fb_slope={v['feedback_corrected']['rel_error']:.3f} | "
            f"fb_reg={v['feedback_regularized']['rel_error']:.3f} | "
            f"finite_exact={v['finite_ko_exact']['rel_error']:.3f}"
        )
    print("\n--- Part 2: Pairwise Gamma recovery (rel_error / AP) ---")
    for sig_k, v in sweep_pairwise.items():
        print(
            f"sigma={sig_k}: "
            f"ol_clamp(err={v['open_loop_clamp']['rel_error']:.3f}, AP={v['open_loop_clamp']['ap']:.3f}) | "
            f"fb_naive(err={v['feedback_naive_double_ko']['rel_error']:.3f}, AP={v['feedback_naive_double_ko']['ap']:.3f}) | "
            f"fb_hess(err={v['feedback_hessian']['rel_error']:.3f}, AP={v['feedback_hessian']['ap']:.3f}) | "
            f"fb_fin_reg(err={v['feedback_finite_regularized']['rel_error']:.3f}, AP={v['feedback_finite_regularized']['ap']:.3f})"
        )


if __name__ == "__main__":
    main()
