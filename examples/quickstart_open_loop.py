"""Quickstart 1: Open-loop MemDyn fitting, counterfactual attribution, and hysteresis portraits."""

import numpy as np

from memdyn import MemDynModel


def main() -> None:
    rng = np.random.default_rng(42)
    batch, n_times, n_sources, n_targets = 12, 24, 4, 3
    dt = 0.25
    t = np.arange(n_times) * dt

    # Smooth pulse drives with onset + post-shutoff washout
    u = np.zeros((batch, n_times, n_sources), dtype=np.float64)
    for b in range(batch):
        for s in range(n_sources):
            t_on = rng.uniform(0.25, 1.0)
            dur = rng.uniform(1.0, 2.5)
            amp = rng.uniform(0.5, 1.4)
            u[b, :, s] = amp * (t >= t_on) * (t <= t_on + dur)

    # Planted sparse causal graph with delayed memory + pairwise cooperativity
    w_true = np.array(
        [[0.9, 0.0, -0.5], [0.0, 0.8, 0.6], [-0.7, 0.0, 0.0], [0.0, -0.6, 0.7]]
    )
    y = np.zeros((batch, n_times, n_targets), dtype=np.float64)
    z = np.zeros((batch, n_sources), dtype=np.float64)
    h = np.zeros((batch, n_sources), dtype=np.float64)
    for ti in range(1, n_times):
        act = np.tanh(u[:, ti - 1, :])
        rate = np.where(np.abs(act) > 0.1, 2.4, 0.45)  # fast loading, slow washout hysteresis
        z = z + dt * rate * (act - z)
        h = h + dt * rate * (z - h)
        coop = (h[:, 0] * h[:, 1])[:, None] * np.array([[0.4, -0.3, 0.2]])
        y[:, ti, :] = y[:, ti - 1, :] + dt * (h @ w_true + coop - 0.6 * y[:, ti - 1, :])

    model = MemDynModel(n_channels=3, hidden_width=4, cooperativity=True)
    model.fit(
        u[:8],
        y[:8],
        dt=dt,
        substeps=2,
        val_data=(u[8:10], y[8:10]),
        seeds=(101,),
        reg_grid=(1e-4, 1e-3),
        total_updates=160,
    )
    pred = model.predict(u[10:], y0=y[10:, 0, :])
    mse = float(np.mean((pred[:, 1:] - y[10:, 1:]) ** 2))
    eff = model.attribute(u[10:], y0=y[10:, 0, :])  # (S, B, T, N)
    port = model.hysteresis_portrait(time_unit_scale=1.0)
    print(f"MemDynModel ({model.n_params} params) | test MSE = {mse:.5f}")
    print(f"Attribution tensor shape: {eff.shape}")
    print(f"Gauge-invariant hysteresis ratios H = tau_off / tau_on: {np.round(port.hysteresis_ratio, 3)}")


if __name__ == "__main__":
    main()
