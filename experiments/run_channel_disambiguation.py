"""Experiment C: Experimentally Resolving Non-Identifiable Channel Decompositions.

Directly validates Proposition 3 and Appendix A.9 using the explicit ambiguous system:
    System A: (2/3) T_{1,3}(s) + (1/4) T_{2,4}(s)
    System B: (3/4) T_{1,4}(s) + (1/6) T_{2,3}(s)

Both systems share identical single-source transfer function
    F(s) = 1/(s+1) + 1/(s+2) - 1/(s+3) - 1/(s+4)
and therefore produce identical single-source target responses y(t) under arbitrary
inputs and arbitrarily dense sampling (exact 50% chance distinguishability).

Introducing a controlled second source k with known pairwise interaction Gamma_{ikj} != 0
equilibrated at activity b != 0 isolates the mean memory response
    Delta f(t) = Gamma_{ikj} * b * h_bar_i(t),
whose transfer function T_bar(s) = (1/2) (T_{p1,q1}(s) + T_{p2,q2}(s)) differs strictly
between System A and System B and recovers the exact partner pole via
    q = (R * rho * p) / (R * rho - p).

Quantifies:
  1. Single-source indistinguishability (< 1e-14 trajectory difference; exact 50% accuracy).
  2. Exact residue-formula pole recovery at zero noise (q = 3.000 vs 4.000).
  3. Recovery probability under increasing observation noise sigma and decreasing sampling
     frequency N_obs, compared against the exact Gaussian discrimination curve Phi(d / (2 sigma_eff)).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memdyn.theory_identifiability import partner_pole_from_mean_residue  # noqa: E402

OUT_DIR = ROOT / "output" / "reruns" / "channel_disambiguation"

# System A: (2/3) T_{1,3} + (1/4) T_{2,4}
# System B: (3/4) T_{1,4} + (1/6) T_{2,3}
SYSTEM_A = {
    "name": "A: (1,3) & (2,4)",
    "pairs": [(1.0, 3.0), (2.0, 4.0)],
    "weights": [2.0 / 3.0, 1.0 / 4.0],
}
SYSTEM_B = {
    "name": "B: (1,4) & (2,3)",
    "pairs": [(1.0, 4.0), (2.0, 3.0)],
    "weights": [3.0 / 4.0, 1.0 / 6.0],
}


def _two_stage_step_exact(t: np.ndarray, p: float, q: float) -> np.ndarray:
    """Exact unit step response of two-stage cascade T_{p,q}(s) = p*q / ((s+p)(s+q))."""
    return 1.0 - (q * np.exp(-p * t) - p * np.exp(-q * t)) / (q - p)


def _convolve_exp_step_exact(t: np.ndarray, p: float, q: float, delta: float) -> np.ndarray:
    """Exact solution y(t) to dy/dt + delta * y = h_{p,q}(t), y(0) = 0 (distinct delta, p, q)."""
    # Integrate e^{-delta (t - s)} [1 - (q e^{-p s} - p e^{-q s}) / (q - p)] ds from 0 to t
    term_const = (1.0 - np.exp(-delta * t)) / delta
    term_p = (np.exp(-p * t) - np.exp(-delta * t)) / (delta - p)
    term_q = (np.exp(-q * t) - np.exp(-delta * t)) / (delta - q)
    return term_const - (q * term_p - p * term_q) / (q - p)


def _simulate_system_ode(
    system: dict,
    a_step: float,
    b_partner: float,
    gamma_val: float,
    delta: float,
    t_eval: np.ndarray,
    b_partner_weight: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the exact 2-source MemDyn ODE under equilibrated partner b_partner and stepped source a_step."""
    (p1, q1), (p2, q2) = system["pairs"]
    w1, w2 = system["weights"]

    def _rhs(_t: float, s: np.ndarray) -> list[float]:
        z1, h1, z2, h2, y = s
        dz1 = p1 * (a_step - z1)
        dh1 = q1 * (z1 - h1)
        dz2 = p2 * (a_step - z2)
        dh2 = q2 * (z2 - h2)
        h_bar = 0.5 * (h1 + h2)
        prod = w1 * h1 + w2 * h2 + b_partner_weight * b_partner + gamma_val * b_partner * h_bar
        dy = prod - delta * y
        return [dz1, dh1, dz2, dh2, dy]

    # Partner source k is equilibrated at b_partner, so target starts at its partner-only equilibrium
    y0 = (b_partner_weight * b_partner) / delta
    sol = solve_ivp(
        _rhs,
        [float(t_eval[0]), float(t_eval[-1])],
        [0.0, 0.0, 0.0, 0.0, y0],
        t_eval=t_eval,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    h_bar_traj = 0.5 * (sol.y[1] + sol.y[3])
    y_traj = sol.y[4]
    prod_traj = w1 * sol.y[1] + w2 * sol.y[3] + b_partner_weight * b_partner + gamma_val * b_partner * h_bar_traj
    return h_bar_traj, prod_traj, y_traj


def _four_condition_difference(
    system: dict,
    a_step: float,
    b_partner: float,
    gamma_val: float,
    delta: float,
    t_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact four-condition target and production differences via ODE integration."""
    _, p_ab, y_ab = _simulate_system_ode(system, a_step, b_partner, gamma_val, delta, t_eval)
    _, p_a0, y_a0 = _simulate_system_ode(system, a_step, 0.0, gamma_val, delta, t_eval)
    _, p_0b, y_0b = _simulate_system_ode(system, 0.0, b_partner, gamma_val, delta, t_eval)
    _, p_00, y_00 = _simulate_system_ode(system, 0.0, 0.0, gamma_val, delta, t_eval)
    diff_prod = p_ab - p_a0 - p_0b + p_00
    diff_y = y_ab - y_a0 - y_0b + y_00
    return diff_prod, diff_y


def _recover_partner_via_residues(
    t_grid: np.ndarray,
    h_bar_obs: np.ndarray,
    known_poles: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0),
) -> dict[str, float]:
    """Fit mean step response 1 - sum_m c_m e^{-lambda_m t} and invert partner pole q(p=1).

    For T_bar(s) = sum_m rho_m / (s + lambda_m), the unit step response is
        h_bar(t) = 1 - sum_m (rho_m / lambda_m) * exp(-lambda_m t).
    Hence rho_m = lambda_m * c_m, and Appendix A.9 Eq. (1133) yields q = 2 * rho_1 * p_1 / (2 * rho_1 - p_1).
    """
    # Design matrix for 1 - h_bar(t) = sum_m (rho_m / lambda_m) exp(-lambda_m t)
    poles = np.asarray(known_poles, dtype=np.float64)
    basis = np.exp(-np.outer(t_grid, poles))  # (T, 4)
    c_hat, _, _, _ = np.linalg.lstsq(basis, 1.0 - h_bar_obs, rcond=None)
    rho_hat = poles * c_hat  # residues of T_bar(s) at -poles
    q_partner_for_p1 = partner_pole_from_mean_residue(poles[0], rho_hat[0], n_channels=2)
    q_partner_for_p2 = partner_pole_from_mean_residue(poles[1], rho_hat[1], n_channels=2)
    return {
        "residues": rho_hat.tolist(),
        "q_partner_for_p1": float(q_partner_for_p1),
        "q_partner_for_p2": float(q_partner_for_p2),
    }


def _recover_partner_from_noisy_target_lsq(
    t_grid: np.ndarray,
    diff_y_obs: np.ndarray,
    a_step: float,
    b_partner: float,
    gamma_val: float,
    delta: float,
    known_poles: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0),
) -> tuple[int, float]:
    """Estimate residues directly from integrated 4-condition target observations without differentiation."""
    # Exact target response to unit-scale mode exp(-lambda_m t) convolved with exp(-delta t):
    # diff_y(t) = gamma * b * a * [ (1 - e^{-delta t})/delta - sum_m (rho_m / lambda_m) * (e^{-lambda_m t} - e^{-delta t}) / (delta - lambda_m) ]
    scale = gamma_val * b_partner * a_step
    poles = np.asarray(known_poles, dtype=np.float64)
    term_const = (1.0 - np.exp(-delta * t_grid)) / delta
    rhs = term_const - diff_y_obs / scale
    basis = np.stack(
        [(np.exp(-lam * t_grid) - np.exp(-delta * t_grid)) / (delta - lam) for lam in poles],
        axis=1,
    )
    c_hat, _, _, _ = np.linalg.lstsq(basis, rhs, rcond=None)
    rho_hat = poles * c_hat
    q1_est = partner_pole_from_mean_residue(poles[0], rho_hat[0], n_channels=2)
    # Classify A (q1=3) vs B (q1=4) by proximity of rho_1 to 3/4 vs 2/3
    pred_sys = 0 if abs(rho_hat[0] - 0.75) < abs(rho_hat[0] - (2.0 / 3.0)) else 1
    return pred_sys, float(q1_est)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    a_step = 0.8
    b_partner = 0.8
    gamma_val = 1.0
    delta = 0.75  # distinct from all four poles {1, 2, 3, 4}
    t_horizon = 4.5

    noise_grid = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08]
    freq_grid = [5, 8, 12, 20, 40, 80, 160]
    n_trials = 2000

    design = {
        "benchmark": "channel_pairing_disambiguation_proposition3",
        "system_a": SYSTEM_A,
        "system_b": SYSTEM_B,
        "a_step": a_step,
        "b_partner": b_partner,
        "gamma": gamma_val,
        "delta": delta,
        "t_horizon": t_horizon,
        "noise_grid": noise_grid,
        "n_obs_grid": freq_grid,
        "n_trials_per_cell": n_trials,
    }
    design_bytes = (json.dumps(design, indent=2) + "\n").encode("utf-8")
    design_sha = hashlib.sha256(design_bytes).hexdigest()
    (OUT_DIR / "design_lock.json").write_bytes(design_bytes)

    # 1. Single-source indistinguishability audit on dense grid (401 points)
    t_dense = np.linspace(0.0, t_horizon, 401)
    _, p_a_single, y_a_single = _simulate_system_ode(SYSTEM_A, a_step, 0.0, gamma_val, delta, t_dense)
    _, p_b_single, y_b_single = _simulate_system_ode(SYSTEM_B, a_step, 0.0, gamma_val, delta, t_dense)
    single_source_prod_max_diff = float(np.max(np.abs(p_a_single - p_b_single)))
    single_source_y_max_diff = float(np.max(np.abs(y_a_single - y_b_single)))
    if single_source_y_max_diff > 1e-11:
        raise AssertionError(f"Single-source trajectories were not identical: {single_source_y_max_diff}")

    # 2. Second-source four-condition separation & noiseless residue recovery
    diff_p_a, diff_y_a = _four_condition_difference(SYSTEM_A, a_step, b_partner, gamma_val, delta, t_dense)
    diff_p_b, diff_y_b = _four_condition_difference(SYSTEM_B, a_step, b_partner, gamma_val, delta, t_dense)
    h_bar_a = diff_p_a / (gamma_val * b_partner * a_step)
    h_bar_b = diff_p_b / (gamma_val * b_partner * a_step)

    # Cross-check analytic mean step response and target convolution
    h_bar_a_exact = 0.5 * (
        _two_stage_step_exact(t_dense, 1.0, 3.0) + _two_stage_step_exact(t_dense, 2.0, 4.0)
    )
    h_bar_b_exact = 0.5 * (
        _two_stage_step_exact(t_dense, 1.0, 4.0) + _two_stage_step_exact(t_dense, 2.0, 3.0)
    )
    analytic_hbar_err = float(
        max(np.max(np.abs(h_bar_a - h_bar_a_exact)), np.max(np.abs(h_bar_b - h_bar_b_exact)))
    )
    y_diff_a_exact = gamma_val * b_partner * a_step * 0.5 * (
        _convolve_exp_step_exact(t_dense, 1.0, 3.0, delta)
        + _convolve_exp_step_exact(t_dense, 2.0, 4.0, delta)
    )
    y_diff_b_exact = gamma_val * b_partner * a_step * 0.5 * (
        _convolve_exp_step_exact(t_dense, 1.0, 4.0, delta)
        + _convolve_exp_step_exact(t_dense, 2.0, 3.0, delta)
    )
    analytic_y_err = float(
        max(np.max(np.abs(diff_y_a - y_diff_a_exact)), np.max(np.abs(diff_y_b - y_diff_b_exact)))
    )

    # Exact noiseless residue formula check (Eq. 1133)
    res_a = _recover_partner_via_residues(t_dense[1:], h_bar_a[1:])
    res_b = _recover_partner_via_residues(t_dense[1:], h_bar_b[1:])
    if abs(res_a["q_partner_for_p1"] - 3.0) > 1e-6 or abs(res_b["q_partner_for_p1"] - 4.0) > 1e-6:
        raise AssertionError(f"Noiseless residue inversion failed: A={res_a}, B={res_b}")

    # 3. Monte Carlo recovery probability grid over (N_obs x sigma)
    # Note: each of the 4 conditions in Delta y = y(a,b) - y(a,0) - y(0,b) + y(0,0)
    # carries independent observation noise N(0, sigma^2), so Delta y has noise SD = 2 * sigma!
    rng = np.random.default_rng(20261222)
    recovery_grid: dict[str, dict[str, dict[str, float]]] = {}

    for n_obs in freq_grid:
        t_obs = np.linspace(t_horizon / n_obs, t_horizon, n_obs)
        # Exact clean templates on t_obs
        mu_y_a = gamma_val * b_partner * a_step * 0.5 * (
            _convolve_exp_step_exact(t_obs, 1.0, 3.0, delta)
            + _convolve_exp_step_exact(t_obs, 2.0, 4.0, delta)
        )
        mu_y_b = gamma_val * b_partner * a_step * 0.5 * (
            _convolve_exp_step_exact(t_obs, 1.0, 4.0, delta)
            + _convolve_exp_step_exact(t_obs, 2.0, 3.0, delta)
        )
        sep_norm = float(np.linalg.norm(mu_y_a - mu_y_b))

        row_dict: dict[str, dict[str, float]] = {}
        for sigma in noise_grid:
            # Effective noise SD on the 4-condition target difference is sqrt(4) * sigma = 2 * sigma
            sigma_diff = 2.0 * sigma
            exact_bayes_acc = float(ndtr(sep_norm / (2.0 * sigma_diff)))

            # Simulate n_trials/2 from System A and n_trials/2 from System B
            half = n_trials // 2
            obs_a = mu_y_a[None, :] + rng.normal(0.0, sigma_diff, size=(half, n_obs))
            obs_b = mu_y_b[None, :] + rng.normal(0.0, sigma_diff, size=(half, n_obs))
            obs_all = np.concatenate([obs_a, obs_b], axis=0)
            true_cls = np.concatenate([np.zeros(half, dtype=np.int64), np.ones(half, dtype=np.int64)])

            # (a) Single-source baseline (identical templates -> exact 0.50 with random tie-break)
            single_acc = float(np.mean(rng.integers(0, 2, size=n_trials) == true_cls))

            # (b) Second-source matched-template Bayes classifier on 4-condition target difference
            d_a = np.sum((obs_all - mu_y_a[None, :]) ** 2, axis=1)
            d_b = np.sum((obs_all - mu_y_b[None, :]) ** 2, axis=1)
            pred_bayes = (d_b < d_a).astype(np.int64)
            emp_bayes_acc = float(np.mean(pred_bayes == true_cls))

            # (c) Second-source direct residue-inversion classifier (no template knowledge, only poles!)
            # Vectorized linear least-squares residue inversion across all n_trials
            poles = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
            term_const = (1.0 - np.exp(-delta * t_obs)) / delta
            basis = np.stack(
                [(np.exp(-lam * t_obs) - np.exp(-delta * t_obs)) / (delta - lam) for lam in poles],
                axis=1,
            )  # (n_obs, 4)
            pinv_b = np.linalg.pinv(basis)  # (4, n_obs)
            rhs_all = term_const[None, :] - obs_all / (gamma_val * b_partner * a_step)
            c_all = rhs_all @ pinv_b.T  # (n_trials, 4)
            rho1_all = poles[0] * c_all[:, 0]
            pred_res = (np.abs(rho1_all - 0.75) >= np.abs(rho1_all - (2.0 / 3.0))).astype(np.int64)
            emp_res_acc = float(np.mean(pred_res == true_cls))

            row_dict[f"{sigma:.4f}"] = {
                "template_l2_separation": sep_norm,
                "exact_bayes_acc": exact_bayes_acc,
                "empirical_bayes_acc": emp_bayes_acc,
                "empirical_residue_acc": emp_res_acc,
                "single_source_chance_acc": single_acc,
            }
        recovery_grid[str(n_obs)] = row_dict

    # Store compact waveform curves for plotting
    t_plot_idx = np.linspace(0, len(t_dense) - 1, 91, dtype=int)
    waveforms = {
        "t": t_dense[t_plot_idx].tolist(),
        "single_source_y_a": y_a_single[t_plot_idx].tolist(),
        "single_source_y_b": y_b_single[t_plot_idx].tolist(),
        "h_bar_a": h_bar_a[t_plot_idx].tolist(),
        "h_bar_b": h_bar_b[t_plot_idx].tolist(),
        "diff_y_a": diff_y_a[t_plot_idx].tolist(),
        "diff_y_b": diff_y_b[t_plot_idx].tolist(),
    }

    elapsed = time.time() - t0
    payload = {
        "design_sha256": design_sha,
        "elapsed_seconds": elapsed,
        "single_source_prod_max_diff": single_source_prod_max_diff,
        "single_source_y_max_diff": single_source_y_max_diff,
        "analytic_hbar_max_err": analytic_hbar_err,
        "analytic_diff_y_max_err": analytic_y_err,
        "noiseless_residue_recovery_a": res_a,
        "noiseless_residue_recovery_b": res_b,
        "recovery_grid": recovery_grid,
        "waveforms": waveforms,
    }
    (OUT_DIR / "scores.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Experiment C completed in {elapsed:.2f}s")
    print(f"Single-source max |y_A - y_B| = {single_source_y_max_diff:.2e}")
    print(
        f"Noiseless residue recovery: System A q(p=1)={res_a['q_partner_for_p1']:.6f} (true 3), "
        f"System B q(p=1)={res_b['q_partner_for_p1']:.6f} (true 4)"
    )
    print("\n--- Recovery accuracy (Bayes / Residue) across N_obs & sigma ---")
    for n_obs in (12, 40, 160):
        row = recovery_grid[str(n_obs)]
        parts = [
            f"sig={s}: {row[s]['empirical_bayes_acc']:.3f} (th={row[s]['exact_bayes_acc']:.3f})"
            for s in ("0.0010", "0.0050", "0.0200", "0.0800")
        ]
        print(f"  N_obs={n_obs:3d}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
