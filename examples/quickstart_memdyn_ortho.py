"""Quickstart 3: MemDynOrtho for partially observed systems with exact 0.0% Stage-1 drift."""

import numpy as np

from memdyn import MemDynOrtho


def main() -> None:
    rng = np.random.default_rng(7)
    batch, n_times, n_all, n_obs, n_targets = 14, 20, 5, 3, 3
    dt = 0.25
    t = np.arange(n_times) * dt

    # 3 observed sources + 2 unmeasured sources partially correlated with observed ones
    u_all = np.zeros((batch, n_times, n_all))
    for b in range(batch):
        pulse = np.sin(1.8 * t + rng.uniform(0, 2.0)) * (t < 3.0)
        u_all[b, :, :n_obs] = rng.normal(0.0, 0.7, (1, n_obs)) * pulse[:, None]
        u_all[b, :, n_obs:] = 0.5 * u_all[b, :, :2] + rng.normal(0.0, 0.5, (n_times, 2)) * (t < 3.5)[:, None]

    w_all = rng.normal(0.0, 0.7, (n_all, n_targets))
    y = np.zeros((batch, n_times, n_targets))
    for ti in range(1, n_times):
        y[:, ti] = 0.75 * y[:, ti - 1] + 0.25 * np.tanh(u_all[:, ti - 1]) @ w_all

    u_obs = u_all[:, :, :n_obs]
    ortho = MemDynOrtho(base_kwargs={"n_channels": 2, "hidden_width": 4}, latent_dim=6)
    ortho.fit(
        u_obs[:8],
        y[:8],
        dt=dt,
        substeps=2,
        val_data=(u_obs[8:11], y[8:11]),
        seeds=(101,),
        reg_grid=(1e-4, 1e-3),
        total_updates=120,
    )
    y_obs_only = ortho.predict_observed(u_obs[11:], y0=y[11:, 0, :])
    y_total = ortho.predict(u_obs[11:], y0=y[11:, 0, :])
    mse_s1 = float(np.mean((y_obs_only[:, 1:] - y[11:, 1:]) ** 2))
    mse_tot = float(np.mean((y_total[:, 1:] - y[11:, 1:]) ** 2))

    # Stage-1 branch is frozen identically to standalone MemDynModel (0.0% drift)
    assert ortho.base_model_ is not None
    drift = float(np.max(np.abs(y_obs_only - ortho.base_model_.predict(u_obs[11:], y0=y[11:, 0, :]))))
    print(f"MemDynOrtho ({ortho.n_params} params) | Stage-1 MSE={mse_s1:.5f} | Total MSE={mse_tot:.5f} | Stage-1 drift={drift:.1e}")


if __name__ == "__main__":
    main()
