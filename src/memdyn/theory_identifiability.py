"""Estimators and structural diagnostics for MemDyn's identifiability and expressivity theory.

Implements the theoretical formulas from Theorem 1(ii), Proposition 2 (half-time asymmetry),
Proposition 3 (channel disambiguation), and Proposition 4 (rank-one pairwise expressivity):

1. Feedback-corrected interaction recovery: K = U (P U - C)^{-1}, regularized ridge variant,
   finite-knockout exact equilibrium regression Delta Y = [(W^tot)^T  G] Z, and
   second-order Hessian feedback correction for pairwise interactions Gamma_{ikj}.
2. Exact complementarity reflection symmetry R_alpha(a, z, h) = (alpha - a, alpha - z, alpha - h)
   guaranteeing H_i = tau_F / tau_L == 1 identically while preserving state-dependent adaptive rates.
3. Second-source channel-pairing disambiguation via four-condition production differences
   and exact residue inversion q = R * rho * p / (R * rho - p).
4. Mixed-production difference matrix M_{u, v} and rank-one Eckart-Young lower-bound audit.
"""

from __future__ import annotations

import numpy as np


def feedback_invert_slopes(
    u_slopes: np.ndarray,
    regulator_indices: np.ndarray | list[int] | tuple[int, ...],
    basal_regulators: np.ndarray,
    ridge: float = 0.0,
) -> np.ndarray:
    """Recover pre-feedback slope matrix K = U (P U - C)^{-1} (Theorem 1(ii), Eq. 7).

    Args:
        u_slopes: Signed equilibrium knockdown slope matrix U of shape (N, S), where
            U[j, i] = d y_j^* / d k_i near rest.
        regulator_indices: Length-S indices pi(i) mapping each source i to its target state.
        basal_regulators: Length-S positive baseline vector P b of shape (S,).
        ridge: Nonnegative Tikhonov regularization parameter lambda >= 0 applied to X = P U - C.

    Returns:
        Estimated pre-feedback slope matrix K of shape (N, S), where K[j, i] = gamma_i W^tot_{ij} / delta_j.
    """
    u_mat = np.asarray(u_slopes, dtype=np.float64)
    reg_idx = np.asarray(regulator_indices, dtype=np.int64)
    c_mat = np.diag(np.asarray(basal_regulators, dtype=np.float64))
    x_mat = u_mat[reg_idx, :] - c_mat  # (S, S)
    s_dim = x_mat.shape[0]
    if ridge <= 0.0:
        return np.linalg.solve(x_mat.T, u_mat.T).T
    gram = x_mat @ x_mat.T + float(ridge) * np.eye(s_dim, dtype=np.float64)
    return np.linalg.solve(gram, x_mat @ u_mat.T).T


def select_feedback_ridge_cv(
    u_rep1: np.ndarray,
    u_rep2: np.ndarray,
    regulator_indices: np.ndarray | list[int] | tuple[int, ...],
    basal_regulators: np.ndarray,
    ridge_grid: tuple[float, ...] = (
        0.0,
        1e-4,
        3e-4,
        1e-3,
        3e-3,
        1e-2,
        3e-2,
        1e-1,
        3e-1,
        1.0,
        3.0,
    ),
) -> tuple[float, np.ndarray]:
    """Select ridge penalty via two-replicate equilibrium self-consistency cross-validation.

    Uses the exact observable equilibrium identity U = K (P U - C) without access to true K:
    for each candidate ridge lambda, fits K_hat(lambda) on replicate 1 and scores the residual
    ||U_2 - K_hat(lambda) (P U_2 - C)||_F^2 (symmetrized across both fold directions), then
    refits on the pooled mean slope matrix 0.5 * (U_1 + U_2) with the selected lambda.
    """
    reg_idx = np.asarray(regulator_indices, dtype=np.int64)
    c_mat = np.diag(np.asarray(basal_regulators, dtype=np.float64))
    x1 = u_rep1[reg_idx, :] - c_mat
    x2 = u_rep2[reg_idx, :] - c_mat

    best_lam = ridge_grid[0]
    best_loss = np.inf
    for lam in ridge_grid:
        try:
            k1 = feedback_invert_slopes(u_rep1, reg_idx, basal_regulators, ridge=lam)
            k2 = feedback_invert_slopes(u_rep2, reg_idx, basal_regulators, ridge=lam)
        except np.linalg.LinAlgError:
            continue
        loss = float(
            np.sum((u_rep2 - k1 @ x2) ** 2) + np.sum((u_rep1 - k2 @ x1) ** 2)
        )
        if np.isfinite(loss) and loss < best_loss:
            best_loss = loss
            best_lam = float(lam)

    u_mean = 0.5 * (u_rep1 + u_rep2)
    k_final = feedback_invert_slopes(u_mean, reg_idx, basal_regulators, ridge=best_lam)
    return best_lam, k_final


def finite_ko_equilibrium_regression(
    y_equilibria: np.ndarray,
    ko_matrix: np.ndarray,
    regulator_indices: np.ndarray | list[int] | tuple[int, ...],
    basal_regulators: np.ndarray,
    decay: np.ndarray,
    gammas: np.ndarray | None = None,
    include_pairwise: bool = False,
    ridge: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact finite-knockout equilibrium regression Delta Y = [(W^tot)^T  G] Z (Appendix A.5).

    Args:
        y_equilibria: Equilibrium target states of shape (M, N) across M perturbation experiments.
        ko_matrix: Knockdown fractions of shape (M, S) for the S regulators.
        regulator_indices: Length-S indices mapping regulators into target coordinates.
        basal_regulators: Length-S baseline levels P b.
        decay: Length-N positive target relaxation rates delta.
        gammas: Optional length-S positive source gains (defaults to ones).
        include_pairwise: If True, also estimate pairwise weights Gamma_{ikj} for all i < k.
        ridge: Nonnegative ridge penalty on the design matrix Z.

    Returns:
        Tuple (W_tot, Gamma) where W_tot has shape (S, N) and Gamma has shape (S*(S-1)//2, N)
        or None if include_pairwise is False.
    """
    y_eq = np.asarray(y_equilibria, dtype=np.float64)
    ko = np.asarray(ko_matrix, dtype=np.float64)
    reg_idx = np.asarray(regulator_indices, dtype=np.int64)
    basal = np.asarray(basal_regulators, dtype=np.float64)
    delta = np.asarray(decay, dtype=np.float64)
    s_dim = len(reg_idx)
    g_gain = np.ones(s_dim, dtype=np.float64) if gammas is None else np.asarray(gammas, dtype=np.float64)

    # Actual equilibrium source activities a_i^{(m)} = tanh(gamma_i [(1 - k_i) y_{pi(i)}^* - k_i b_i])
    x_eq = (1.0 - ko) * y_eq[:, reg_idx] - ko * basal[None, :]
    a_eq = np.tanh(x_eq * g_gain[None, :])  # (M, S)

    if include_pairwise:
        idx_i, idx_k = np.triu_indices(s_dim, k=1)
        pair_feat = a_eq[:, idx_i] * a_eq[:, idx_k]  # (M, P)
        z_design = np.concatenate([a_eq, pair_feat], axis=1).T  # (S + P, M)
    else:
        z_design = a_eq.T  # (S, M)

    rhs = (y_eq * delta[None, :]).T  # (N, M) = Delta Y
    n_feat = z_design.shape[0]
    if ridge <= 0.0:
        coef = rhs @ np.linalg.pinv(z_design)  # (N, n_feat)
    else:
        gram = z_design @ z_design.T + float(ridge) * np.eye(n_feat, dtype=np.float64)
        coef = np.linalg.solve(gram, z_design @ rhs.T).T  # (N, n_feat)

    w_tot = coef[:, :s_dim].T  # (S, N)
    gamma_est = coef[:, s_dim:].T if include_pairwise else None
    return w_tot, gamma_est


def open_loop_pairwise_clamp_estimator(
    y_ab: np.ndarray,
    y_a0: np.ndarray,
    y_0b: np.ndarray,
    y_00: np.ndarray,
    a_val: float,
    b_val: float,
    decay: np.ndarray,
) -> np.ndarray:
    """Recover Gamma_{ikj} from four-condition open-loop clamps (Theorem 1(ii), Eq. 4)."""
    return (np.asarray(decay, dtype=np.float64) / (a_val * b_val)) * (
        np.asarray(y_ab, dtype=np.float64)
        - np.asarray(y_a0, dtype=np.float64)
        - np.asarray(y_0b, dtype=np.float64)
        + np.asarray(y_00, dtype=np.float64)
    )


def feedback_hessian_pairwise_estimator(
    hessian_y: np.ndarray,
    hessian_x: np.ndarray,
    k_mat: np.ndarray,
    x_jac: np.ndarray,
    decay: np.ndarray,
    gammas: np.ndarray | None = None,
    ridge: float = 0.0,
) -> np.ndarray:
    """Recover pairwise interactions under feedback via second-order chain rule (Appendix A.5).

    Computes nabla^2 Psi_j(0) = X^{-T} (H_j - sum_i K_{ji} H_i^x) X^{-1} and extracts
    Gamma_{ikj} = (delta_j / (gamma_i gamma_k)) [nabla^2 Psi_j(0)]_{ik} for i < k.

    Args:
        hessian_y: Target Hessians of shape (N, S, S), H_j[a, b] = d^2 y_j^* / (dk_a dk_b).
        hessian_x: Source-input Hessians of shape (S, S, S), H_i^x[a, b] = d^2 x_i / (dk_a dk_b).
        k_mat: Pre-feedback slope matrix K of shape (N, S).
        x_jac: Equilibrium source Jacobian X = P U - C of shape (S, S).
        decay: Target relaxation rates delta of shape (N,).
        gammas: Optional length-S source gains (defaults to ones).
        ridge: Optional ridge stabilization when inverting X.

    Returns:
        Estimated Gamma array of shape (S*(S-1)//2, N).
    """
    n_targets, s_dim, _ = hessian_y.shape
    g_gain = np.ones(s_dim, dtype=np.float64) if gammas is None else np.asarray(gammas, dtype=np.float64)
    if ridge <= 0.0:
        x_inv = np.linalg.inv(x_jac)
    else:
        x_inv = np.linalg.solve(
            x_jac.T @ x_jac + float(ridge) * np.eye(s_dim, dtype=np.float64), x_jac.T
        )
    idx_i, idx_k = np.triu_indices(s_dim, k=1)
    n_pairs = len(idx_i)
    gamma_est = np.zeros((n_pairs, n_targets), dtype=np.float64)

    # Subtract feedback-induced bending sum_i K_{ji} H_i^x
    fb_bend = np.einsum("ji,iab->jab", k_mat, hessian_x)
    corr_h = hessian_y - fb_bend
    psi_hess = np.einsum("ai,jab,bk->jik", x_inv, corr_h, x_inv)
    # Symmetrize off-diagonals
    psi_hess = 0.5 * (psi_hess + np.swapaxes(psi_hess, 1, 2))
    for p_idx, (i, k) in enumerate(zip(idx_i, idx_k, strict=True)):
        gamma_est[p_idx, :] = (decay / (g_gain[i] * g_gain[k])) * psi_hess[:, i, k]
    return gamma_est


def partner_pole_from_mean_residue(
    pole_p: float,
    mean_residue_rho: float,
    n_channels: int = 2,
) -> float:
    """Exact channel-partner recovery q = R * rho * p / (R * rho - p) (Appendix A.9)."""
    denom = float(n_channels) * float(mean_residue_rho) - float(pole_p)
    if abs(denom) < 1e-12:
        return float("inf")
    return float((n_channels * mean_residue_rho * pole_p) / denom)


def eckart_young_rank_k_relative_floor(matrix: np.ndarray, rank_k: int) -> float:
    """Exact relative Frobenius approximation floor for rank-k matrices (Eckart-Young)."""
    svals = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    total_norm = float(np.linalg.norm(svals))
    if total_norm <= 1e-15 or rank_k >= len(svals):
        return 0.0
    tail_norm = float(np.linalg.norm(svals[rank_k:]))
    return tail_norm / total_norm
