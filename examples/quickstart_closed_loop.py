"""Quickstart 2: Autonomous ClosedLoopMemDyn with zero-shot double-KO rollout & graph recovery."""

import numpy as np

from memdyn import ClosedLoopMemDyn


def _simulate_cyclic(ko: np.ndarray, w: np.ndarray, basal: np.ndarray, n_times: int, dt: float) -> np.ndarray:
    b, n = ko.shape
    y = np.zeros((b, n_times, n), dtype=np.float64)
    cur = np.zeros((b, n), dtype=np.float64)
    for ti in range(1, n_times):
        drv = (1.0 - ko) * cur - ko * basal[None, :]
        cur = cur + dt * (np.tanh(drv) @ w - 0.65 * cur)
        y[:, ti, :] = cur
    return y


def main() -> None:
    n_nodes, n_times, dt = 6, 16, 0.25
    basal = np.ones(n_nodes)
    # Directed cycle with one chord (strictly hollow)
    w_true = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        w_true[i, (i + 1) % n_nodes] = 0.9 if i % 2 == 0 else -0.8
    w_true[0, 3] = 0.6

    # Train strictly on WT + single-node knockouts (zero double KOs seen during training!)
    train_ko = np.vstack([np.zeros((1, n_nodes)), np.eye(n_nodes)])
    train_y = _simulate_cyclic(train_ko, w_true, basal, n_times, dt)

    # Zero-shot test on unseen combinatorial double knockouts
    test_ko = np.zeros((3, n_nodes))
    test_ko[0, [0, 2]] = 1.0
    test_ko[1, [1, 4]] = 1.0
    test_ko[2, [2, 5]] = 1.0
    test_y = _simulate_cyclic(test_ko, w_true, basal, n_times, dt)

    model = ClosedLoopMemDyn(n_channels=3, hidden_width=4, hollow=True, cooperativity=False)
    model.fit(
        train_y,
        dt=dt,
        substeps=2,
        ko_mask=train_ko,
        basal_levels=basal,
        seeds=(101,),
        reg_grid=(1e-4, 1e-3),
        total_updates=180,
    )
    pred_2ko = model.predict(test_ko)
    mse = float(np.mean((pred_2ko[:, 1:] - test_y[:, 1:]) ** 2))
    g = model.interaction_matrix
    off = ~np.eye(n_nodes, dtype=bool)
    true_edges = np.abs(w_true[off]) > 0.0
    mean_pos = float(np.mean(g[off][true_edges]))
    mean_neg = float(np.mean(g[off][~true_edges]))
    print(f"ClosedLoopMemDyn ({model.n_params} params) | zero-shot double-KO MSE = {mse:.5f}")
    print(f"Graph sensitivity: true edges mean={mean_pos:.4f} vs. non-edges mean={mean_neg:.4f}")


if __name__ == "__main__":
    main()
