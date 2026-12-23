"""Experiment B: Does Kinetic Asymmetry Improve Repeated-Pulse Prediction in Yeast?

Tests Proposition 2 (half-time asymmetry) on live-cell yeast Msn2 microscopy under the
exact frozen-readout six-promoter protocol (+ RTN2 reported separately):
  - Local Constant: constant rates (no adaptation, H == 1 identically).
  - Complementarity-constrained MemDyn: state-dependent adaptive rates constrained by
    exact reflection symmetry R_alpha(xi) = alpha - xi, enforcing h^-(t) = alpha - h^+(t)
    and H(alpha) == 1 identically with identical parameter count to Standard MemDyn.
  - Standard MemDyn: unconstrained adaptive rates allowing H != 1.

Investigates:
  1. Whether enforcing complementarity degrades repeated-pulse prediction (both MEMORY and BOTH modes).
  2. Whether degradation is larger for slow chromatin-remodeled promoters (ALD3, DDR2, SIP18, TKL2)
     than fast open promoters (DCS2, HXK1).
  3. Association between degradation Delta MSE (and log MSE ratio) and |log H| across promoters.
  4. Persistence of the association across step amplitudes alpha in {0.4, 0.6, 0.8} and across
     individual initialization seeds (3 starts x 2 readout seeds = 6 seed replicates per promoter).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=14")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.flatten_util import ravel_pytree  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memdyn.datasets import (  # noqa: E402
    MSN2_PROMOTERS,
    build_rk4_stage_grid,
    load_archived_json,
    load_msn2_population_trace,
)
from memdyn.dynamics import RateInputMode  # noqa: E402
from memdyn.training import make_rate_starts  # noqa: E402

OUT_DIR = ROOT / "output" / "reruns" / "yeast_asymmetry_control"
STAGE3 = ROOT / "results" / "stage3"
RAW_MSN2 = Path(os.environ.get("MEMDYN_DATA_DIR", ROOT / "data/raw")) / "msn2"

PRIMARY_PROMOTERS: tuple[str, ...] = ("ALD3", "DCS2", "DDR2", "HXK1", "SIP18", "TKL2")
SLOW_PROMOTERS: tuple[str, ...] = ("ALD3", "DDR2", "SIP18", "TKL2")
FAST_PROMOTERS: tuple[str, ...] = ("DCS2", "HXK1")
READOUT_SEEDS: tuple[int, ...] = (416, 819)
STEP_AMPLITUDES: tuple[float, ...] = (0.4, 0.6, 0.8)


def _active_rows(mode: RateInputMode) -> tuple[int, ...]:
    if mode == RateInputMode.CONSTANT:
        return ()
    if mode == RateInputMode.ACTIVITY:
        return (0,)
    if mode == RateInputMode.MEMORY:
        return (1, 2)
    return (0, 1, 2)


def _unpack_joint_weights(vec: np.ndarray) -> dict[str, np.ndarray]:
    shapes = [
        ("bias", (4,)),
        ("decay", (7,)),
        ("direct", (1, 7)),
        ("input", (3, 4)),
        ("mix", (3, 7)),
        ("on", (3,)),
        ("output", (3, 4)),
        ("rate", (3,)),
    ]
    out: dict[str, np.ndarray] = {}
    idx = 0
    for name, sh in shapes:
        sz = int(np.prod(sh))
        out[name] = vec[idx : idx + sz].reshape(sh)
        idx += sz
    return out


def _compute_half_time_and_rate_span(
    p_tree: dict[str, np.ndarray],
    delayed_w: np.ndarray,
    mode: RateInputMode,
    complementary: bool,
    alpha_comp: float,
    alpha_diag: float,
    dt_sim: float = 0.01,
    max_time_h: float = 12.0,
) -> dict[str, float]:
    """Simulate exact RK4 loading/washout step responses in float64 to measure H(alpha_diag)."""
    rows = _active_rows(mode)
    ch_w = np.abs(delayed_w)
    ch_w = ch_w / max(1e-12, float(np.sum(ch_w)))

    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    def _rate(a_s: float, z: np.ndarray, h: np.ndarray) -> np.ndarray:
        logits = p_tree["rate"].copy()
        if rows:
            def _mlp(av: float, zv: np.ndarray, hv: np.ndarray) -> np.ndarray:
                v = p_tree["bias"].copy()[None, :]
                for k, row_idx in enumerate(rows):
                    feat = (np.full_like(zv, av), zv, hv)[row_idx]
                    v = v + feat[:, None] * p_tree["input"][k][None, :]
                return np.sum(np.tanh(v) * p_tree["output"], axis=-1)

            if complementary:
                logits = logits + 0.5 * (
                    _mlp(a_s, z, h) + _mlp(alpha_comp - a_s, alpha_comp - z, alpha_comp - h)
                )
            else:
                logits = logits + _mlp(a_s, z, h)
        return 0.05 + 13.95 * _sigmoid(logits)

    def _integrate(init_v: float, a_s: float, rising: bool) -> tuple[float, float, float, np.ndarray]:
        z = np.full(3, init_v, dtype=np.float64)
        h = np.full(3, init_v, dtype=np.float64)
        n_steps = int(round(max_time_h / dt_sim))
        prev_r = 0.0 if rising else 1.0
        tau_h = max_time_h
        found = False
        r_min = np.inf
        r_max = -np.inf
        sample_stride = max(1, int(round(0.05 / dt_sim)))
        curve = [prev_r]
        for st in range(1, n_steps + 1):
            l1 = _rate(a_s, z, h)
            r_min = min(r_min, float(np.min(l1)))
            r_max = max(r_max, float(np.max(l1)))
            k1z, k1h = l1 * (a_s - z), l1 * (z - h)
            z2, h2 = z + 0.5 * dt_sim * k1z, h + 0.5 * dt_sim * k1h
            l2 = _rate(a_s, z2, h2)
            k2z, k2h = l2 * (a_s - z2), l2 * (z2 - h2)
            z3, h3 = z + 0.5 * dt_sim * k2z, h + 0.5 * dt_sim * k2h
            l3 = _rate(a_s, z3, h3)
            k3z, k3h = l3 * (a_s - z3), l3 * (z3 - h3)
            z4, h4 = z + dt_sim * k3z, h + dt_sim * k3h
            l4 = _rate(a_s, z4, h4)
            k4z, k4h = l4 * (a_s - z4), l4 * (z4 - h4)
            z = z + (dt_sim / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
            h = h + (dt_sim / 6.0) * (k1h + 2.0 * k2h + 2.0 * k3h + k4h)
            r_cur = float(np.sum(ch_w * (h / alpha_diag)))
            if st % sample_stride == 0 and len(curve) <= 60:
                curve.append(r_cur)
            if not found:
                if (rising and r_cur >= 0.5) or ((not rising) and r_cur <= 0.5):
                    denom = r_cur - prev_r
                    frac = np.clip((0.5 - prev_r) / denom, 0.0, 1.0) if abs(denom) > 1e-14 else 0.0
                    tau_h = (st - 1.0 + float(frac)) * dt_sim
                    found = True
            prev_r = r_cur
            if found and len(curve) > 60:
                break
        return tau_h * 60.0, r_min, r_max, np.asarray(curve[:61], dtype=np.float64)

    tau_on_min, rmin_on, rmax_on, c_on = _integrate(0.0, alpha_diag, rising=True)
    tau_off_min, rmin_off, rmax_off, c_off = _integrate(alpha_diag, 0.0, rising=False)
    comp_gap = float(np.max(np.abs((c_on + c_off) - 1.0)))
    return {
        "tau_on_min": tau_on_min,
        "tau_off_min": tau_off_min,
        "H": float(tau_off_min / max(1e-8, tau_on_min)),
        "abs_log_H": float(abs(np.log(max(1e-8, tau_off_min / max(1e-8, tau_on_min))))),
        "complementarity_max_gap": comp_gap,
        "rate_dynamic_range": float(max(rmax_on, rmax_off) / max(1e-8, min(rmin_on, rmin_off))),
    }


def _score_rep_mse(
    pred: np.ndarray,
    truth: np.ndarray,
    obs_min: np.ndarray,
    last_off: list[float],
) -> tuple[float, list[float]]:
    per_sched = []
    for i, stop in enumerate(last_off):
        mask = obs_min > stop
        per_sched.append(float(np.mean((pred[i, mask] - truth[i, mask]) ** 2)))
    return float(np.mean(per_sched)), per_sched


def _build_pmap_solver(
    mode: RateInputMode,
    complementary: bool,
    alpha_comp: float,
    substeps: int = 4,
    total_updates: int = 1600,
    n_channels: int = 3,
    hidden_width: int = 4,
):
    rows = _active_rows(mode)
    template: dict[str, jnp.ndarray] = {"rate": jnp.zeros((n_channels,), dtype=jnp.float32)}
    if rows:
        template["input"] = jnp.zeros((len(rows), hidden_width), dtype=jnp.float32)
        template["bias"] = jnp.zeros((hidden_width,), dtype=jnp.float32)
        template["output"] = jnp.zeros((n_channels, hidden_width), dtype=jnp.float32)
    _, unpack = ravel_pytree(template)
    dt = 2.5 / (60.0 * substeps)

    def _eval_rate(p, a_val, z, h):
        logits = p["rate"]
        if rows:
            def _mlp(av, zv, hv):
                v = p["bias"]
                for k, row_idx in enumerate(rows):
                    feat = (av[:, None], zv, hv)[row_idx]
                    v = v + feat[..., None] * p["input"][k]
                return jnp.sum(jnp.tanh(v) * p["output"], axis=-1)

            if complementary:
                logits = logits + 0.5 * (
                    _mlp(a_val, z, h) + _mlp(alpha_comp - a_val, alpha_comp - z, alpha_comp - h)
                )
            else:
                logits = logits + _mlp(a_val, z, h)
        return 0.05 + 13.95 * jax.nn.sigmoid(logits)

    def forward(theta, direct, mix, decay, tanh_stages):
        p = unpack(theta)

        def rhs(state, a_val):
            z, h, y = state
            rate = _eval_rate(p, a_val, z, h)
            return (
                rate * (a_val[:, None] - z),
                rate * (z - h),
                a_val * direct + h @ mix - decay * y,
            )

        def advance(state, step_inputs):
            a0, am, a1 = step_inputs.T
            k1 = rhs(state, a0)
            k2 = rhs(jax.tree.map(lambda x, d: x + 0.5 * dt * d, state, k1), am)
            k3 = rhs(jax.tree.map(lambda x, d: x + 0.5 * dt * d, state, k2), am)
            k4 = rhs(jax.tree.map(lambda x, d: x + dt * d, state, k3), a1)
            nxt = jax.tree.map(
                lambda x, d1, d2, d3, d4: x + (dt / 6.0) * (d1 + 2 * d2 + 2 * d3 + d4),
                state, k1, k2, k3, k4,
            )
            return nxt, nxt[-1]

        n_sched = tanh_stages.shape[1]
        z0 = jnp.zeros((n_sched, n_channels), dtype=theta.dtype)
        y0 = jnp.zeros((n_sched,), dtype=theta.dtype)
        _, ys = jax.lax.scan(advance, (z0, z0, y0), tanh_stages)
        return ys[2 * substeps - 1 :: 2 * substeps].T

    def train_one(theta0, direct, mix, decay, targets, tanh_stages, weights, rep_stages):
        def loss_fn(th):
            pred = forward(th, direct, mix, decay, tanh_stages)
            return jnp.sum(((pred - targets) ** 2) * weights)

        def body(i, carry):
            th, m, v = carry
            grad = jax.grad(loss_fn)(th)
            grad = grad * jnp.minimum(1.0, 4.0 / (jnp.linalg.norm(grad) + 1e-9))
            step = i + 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * (grad * grad)
            lr = 0.0008 + 0.0082 * 0.5 * (1.0 + jnp.cos(jnp.pi * step / total_updates))
            m_hat = m / (1.0 - 0.9**step)
            v_hat = v / (1.0 - 0.999**step)
            th = th - lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)
            return th, m, v

        th_fin, _, _ = jax.lax.fori_loop(
            0, total_updates, body, (theta0, jnp.zeros_like(theta0), jnp.zeros_like(theta0))
        )
        pred_rep = forward(th_fin, direct, mix, decay, rep_stages)
        return th_fin, loss_fn(th_fin), pred_rep

    n_dev = len(jax.devices())
    if n_dev >= 14:
        runner = jax.pmap(train_one, in_axes=(0, 0, 0, 0, 0, None, None, None))
        use_pmap = True
    else:
        runner = jax.jit(train_one)
        use_pmap = False
    return runner, use_pmap, unpack


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rep_design = load_archived_json(STAGE3, "msn2_repeated_pulses/design.json")
    schedules = rep_design["schedules"]
    last_off = [s["n"] * 5.0 + (s["n"] - 1) * s["gap"] for s in schedules]

    with np.load(STAGE3 / "neural_rate_msn2_transfer" / "training.npz") as tr_f:
        train_y_obs = np.asarray(tr_f["y"], dtype=np.float64)
        scales = np.asarray(tr_f["scales"], dtype=np.float64)
        tf_single = np.asarray(tr_f["tf"], dtype=np.float64)
        train_pulses = [tuple(int(x) for x in row) for row in tr_f["train"]]
        obs_min = np.asarray(tr_f["minutes"], dtype=np.float64)

    with np.load(STAGE3 / "msn2_repeated_pulses" / "predictions.npz") as rep_f:
        rep_drivers = np.asarray(rep_f["drivers"], dtype=np.float64)

    with np.load(STAGE3 / "neural_rate_msn2_transfer" / "final_neural_rate_gw.npz") as base_f:
        base_joint = {s: _unpack_joint_weights(base_f[f"weights_{s}"]) for s in READOUT_SEEDS}

    rep_truth = (
        np.stack(
            [
                np.stack(
                    [
                        load_msn2_population_trace(
                            RAW_MSN2 / f"{g}_{s['id']}_size.mat", "YFP_molecules", obs_min
                        )[0]
                        for g in MSN2_PROMOTERS
                    ],
                    axis=-1,
                )
                for s in schedules
            ],
            axis=0,
        )
        / scales[None, None, :]
    )

    loss_w = np.zeros((16, 24), dtype=np.float64)
    for i, (dur_min, _dose) in enumerate(train_pulses):
        mask = obs_min > dur_min
        loss_w[i, mask] = 1.0 / (16.0 * float(np.sum(mask)))

    substeps = 4
    total_updates = 1600
    tanh_train_stages = jnp.asarray(
        np.tanh(build_rk4_stage_grid(tf_single[:16], substeps_per_knot=substeps)[:, :, 0, :]),
        dtype=jnp.float32,
    )
    tanh_rep_stages = jnp.asarray(
        np.tanh(build_rk4_stage_grid(rep_drivers, substeps_per_knot=substeps)[:, :, 0, :]),
        dtype=jnp.float32,
    )
    loss_w_j = jnp.asarray(loss_w, dtype=jnp.float32)

    configs: list[tuple[str, RateInputMode, bool, float]] = [
        ("constant", RateInputMode.CONSTANT, False, 0.8),
        ("comp_memory_a0.8", RateInputMode.MEMORY, True, 0.8),
        ("std_memory", RateInputMode.MEMORY, False, 0.8),
        ("comp_both_a0.8", RateInputMode.BOTH, True, 0.8),
        ("std_both", RateInputMode.BOTH, False, 0.8),
        ("comp_memory_a0.4", RateInputMode.MEMORY, True, 0.4),
        ("comp_memory_a0.6", RateInputMode.MEMORY, True, 0.6),
    ]

    design = {
        "benchmark": "yeast_msn2_kinetic_asymmetry_complementarity_control",
        "primary_promoters": list(PRIMARY_PROMOTERS),
        "all_promoters": list(MSN2_PROMOTERS),
        "slow_promoters": list(SLOW_PROMOTERS),
        "fast_promoters": list(FAST_PROMOTERS),
        "readout_seeds": list(READOUT_SEEDS),
        "n_starts_per_readout_seed": 3,
        "substeps_per_knot": substeps,
        "total_updates": total_updates,
        "step_amplitudes": list(STEP_AMPLITUDES),
        "models": [c[0] for c in configs],
    }
    design_bytes = (json.dumps(design, indent=2) + "\n").encode("utf-8")
    design_sha = hashlib.sha256(design_bytes).hexdigest()
    (OUT_DIR / "design_lock.json").write_bytes(design_bytes)

    # Pre-stack all 14 (gene, readout_seed) frozen readout parameters along axis 0 for 14-device pmap
    pair_list = [(g_idx, gene, r_seed) for g_idx, gene in enumerate(MSN2_PROMOTERS) for r_seed in READOUT_SEEDS]
    direct_14 = jnp.asarray(
        [float(base_joint[rs]["direct"][0, gi]) for gi, _, rs in pair_list], dtype=jnp.float32
    )
    delayed_14_np = np.stack(
        [base_joint[rs]["mix"][:, gi].astype(np.float64) for gi, _, rs in pair_list], axis=0
    )
    delayed_14 = jnp.asarray(delayed_14_np, dtype=jnp.float32)
    decay_14 = jnp.asarray(
        [float(0.1 + np.logaddexp(0.0, base_joint[rs]["decay"][gi])) for gi, _, rs in pair_list],
        dtype=jnp.float32,
    )
    targets_14 = jnp.asarray(
        np.stack([train_y_obs[:, :, gi] for gi, _, _ in pair_list], axis=0), dtype=jnp.float32
    )

    print(f"JAX host devices: {len(jax.devices())}", flush=True)
    all_results: dict[str, dict[str, dict]] = {g: {} for g in MSN2_PROMOTERS}
    max_comp_h_err = 0.0
    max_comp_curve_gap = 0.0

    for name, mode, comp, alpha_c in configs:
        t_cfg = time.time()
        runner, use_pmap, unpack = _build_pmap_solver(
            mode, comp, alpha_c, substeps=substeps, total_updates=total_updates
        )
        # Build 3 starts x 14 (gene, seed) pairs
        starts_by_s = [[], [], []]
        for gi, _gene, rs in pair_list:
            j_w = base_joint[rs]
            arch_r = {
                "rate": j_w["rate"],
                "input": j_w["input"],
                "bias": j_w["bias"],
                "output": j_w["output"],
            }
            s3 = make_rate_starts(mode, seed=rs + gi, archived_rate_params=arch_r)
            for s_i in range(3):
                starts_by_s[s_i].append(jnp.asarray(s3[s_i], dtype=jnp.float32))

        thetas_3 = []
        losses_3 = []
        preds_3 = []
        for s_i in range(3):
            th0_14 = jnp.stack(starts_by_s[s_i], axis=0)
            if use_pmap:
                th_o, lo_o, pr_o = runner(
                    th0_14, direct_14, delayed_14, decay_14, targets_14,
                    tanh_train_stages, loss_w_j, tanh_rep_stages,
                )
                thetas_3.append(np.asarray(th_o, dtype=np.float64))
                losses_3.append(np.asarray(lo_o, dtype=np.float64))
                preds_3.append(np.asarray(pr_o, dtype=np.float64))
            else:
                th_l, lo_l, pr_l = [], [], []
                for idx14 in range(14):
                    th_i, lo_i, pr_i = runner(
                        th0_14[idx14], direct_14[idx14], delayed_14[idx14], decay_14[idx14],
                        targets_14[idx14], tanh_train_stages, loss_w_j, tanh_rep_stages,
                    )
                    th_l.append(np.asarray(th_i, dtype=np.float64))
                    lo_l.append(float(lo_i))
                    pr_l.append(np.asarray(pr_i, dtype=np.float64))
                thetas_3.append(np.stack(th_l, axis=0))
                losses_3.append(np.asarray(lo_l, dtype=np.float64))
                preds_3.append(np.stack(pr_l, axis=0))

        print(f"  Finished {name} in {time.time() - t_cfg:.1f}s", flush=True)

        # Unpack results per promoter across the two readout seeds & 3 starts
        for g_idx, gene in enumerate(MSN2_PROMOTERS):
            truth_g = rep_truth[:, :, g_idx]
            seed_chosen_preds = []
            seed_chosen_diags = []
            seed_src_losses = []
            start_mses = []
            start_h: dict[str, list[float]] = {f"{a:.1f}": [] for a in STEP_AMPLITUDES}
            rate_spans = []

            for r_i, _rs in enumerate(READOUT_SEEDS):
                idx14 = g_idx * 2 + r_i
                delayed_v = delayed_14_np[idx14]
                s_losses = [losses_3[s_i][idx14] for s_i in range(3)]
                chosen = int(np.argmin(s_losses))
                seed_chosen_preds.append(preds_3[chosen][idx14])
                seed_src_losses.append(float(s_losses[chosen]))

                for s_i in range(3):
                    mse_s, _ = _score_rep_mse(preds_3[s_i][idx14], truth_g, obs_min, last_off)
                    start_mses.append(mse_s)
                    p_tree = {
                        k: np.asarray(v, dtype=np.float64)
                        for k, v in unpack(jnp.asarray(thetas_3[s_i][idx14], dtype=jnp.float32)).items()
                    }
                    diag_s_all = {}
                    for a_diag in STEP_AMPLITUDES:
                        d_s = _compute_half_time_and_rate_span(
                            p_tree, delayed_v, mode, comp, alpha_c, alpha_diag=a_diag
                        )
                        start_h[f"{a_diag:.1f}"].append(d_s["H"])
                        diag_s_all[f"{a_diag:.1f}"] = d_s
                        if abs(a_diag - alpha_c) < 1e-9:
                            rate_spans.append(d_s["rate_dynamic_range"])
                            if comp:
                                max_comp_h_err = max(max_comp_h_err, abs(d_s["H"] - 1.0))
                                max_comp_curve_gap = max(
                                    max_comp_curve_gap, d_s["complementarity_max_gap"]
                                )
                    if s_i == chosen:
                        seed_chosen_diags.append(diag_s_all)

            ens_pred = 0.5 * (seed_chosen_preds[0] + seed_chosen_preds[1])
            ens_mse, per_sched = _score_rep_mse(ens_pred, truth_g, obs_min, last_off)

            diag_by_alpha: dict[str, dict[str, float]] = {}
            for a_diag in STEP_AMPLITUDES:
                ak = f"{a_diag:.1f}"
                d1, d2 = seed_chosen_diags[0][ak], seed_chosen_diags[1][ak]
                diag_by_alpha[ak] = {
                    "tau_on_min": 0.5 * (d1["tau_on_min"] + d2["tau_on_min"]),
                    "tau_off_min": 0.5 * (d1["tau_off_min"] + d2["tau_off_min"]),
                    "H": 0.5 * (d1["H"] + d2["H"]),
                    "abs_log_H": 0.5 * (d1["abs_log_H"] + d2["abs_log_H"]),
                    "complementarity_max_gap": max(
                        d1["complementarity_max_gap"], d2["complementarity_max_gap"]
                    ),
                    "rate_dynamic_range": 0.5 * (d1["rate_dynamic_range"] + d2["rate_dynamic_range"]),
                }

            all_results[gene][name] = {
                "ens_mse": ens_mse,
                "per_schedule_mse": per_sched,
                "source_losses": seed_src_losses,
                "seed_start_mses": start_mses,
                "seed_start_mse_mean": float(np.mean(start_mses)),
                "seed_start_mse_se": float(np.std(start_mses, ddof=1) / np.sqrt(len(start_mses))),
                "seed_start_H_by_alpha": start_h,
                "mean_rate_dynamic_range": float(np.mean(rate_spans)),
                "diagnostics_by_alpha": diag_by_alpha,
            }

    if max_comp_h_err > 1e-6 or max_comp_curve_gap > 1e-6:
        raise AssertionError(
            f"Complementarity constraint violated: max |H-1|={max_comp_h_err}, gap={max_comp_curve_gap}"
        )

    def _group_mean(model_name: str, genes: tuple[str, ...]) -> float:
        return float(np.mean([all_results[g][model_name]["ens_mse"] for g in genes]))

    summary = {
        "max_complementarity_H_deviation": max_comp_h_err,
        "max_complementarity_curve_gap": max_comp_curve_gap,
        "pooled_6_promoter_mse": {c[0]: _group_mean(c[0], PRIMARY_PROMOTERS) for c in configs},
        "pooled_7_promoter_mse": {c[0]: _group_mean(c[0], MSN2_PROMOTERS) for c in configs},
        "slow_4_promoter_mse": {c[0]: _group_mean(c[0], SLOW_PROMOTERS) for c in configs},
        "fast_2_promoter_mse": {c[0]: _group_mean(c[0], FAST_PROMOTERS) for c in configs},
        "mean_rate_dynamic_range_6p": {
            c[0]: float(np.mean([all_results[g][c[0]]["mean_rate_dynamic_range"] for g in PRIMARY_PROMOTERS]))
            for c in configs
        },
    }

    associations: dict[str, dict] = {}
    for alpha_str, comp_key in (
        ("0.4", "comp_memory_a0.4"),
        ("0.6", "comp_memory_a0.6"),
        ("0.8", "comp_memory_a0.8"),
    ):
        for label, gene_set in (("6_primary", PRIMARY_PROMOTERS), ("7_all", MSN2_PROMOTERS)):
            x_log_h = np.array(
                [all_results[g]["std_memory"]["diagnostics_by_alpha"][alpha_str]["abs_log_H"] for g in gene_set]
            )
            mse_std = np.array([all_results[g]["std_memory"]["ens_mse"] for g in gene_set])
            mse_comp = np.array([all_results[g][comp_key]["ens_mse"] for g in gene_set])
            delta_mse = mse_comp - mse_std
            log_ratio = np.log(np.maximum(1e-12, mse_comp) / np.maximum(1e-12, mse_std))

            sp_d = spearmanr(x_log_h, delta_mse)
            pe_d = pearsonr(x_log_h, delta_mse)
            sp_r = spearmanr(x_log_h, log_ratio)
            pe_r = pearsonr(x_log_h, log_ratio)

            x_seeds = np.concatenate(
                [
                    np.abs(np.log(np.maximum(1e-8, all_results[g]["std_memory"]["seed_start_H_by_alpha"][alpha_str])))
                    for g in gene_set
                ]
            )
            d_seeds = np.concatenate(
                [
                    np.asarray(all_results[g][comp_key]["seed_start_mses"])
                    - np.asarray(all_results[g]["std_memory"]["seed_start_mses"])
                    for g in gene_set
                ]
            )
            r_seeds = np.concatenate(
                [
                    np.log(
                        np.maximum(1e-12, all_results[g][comp_key]["seed_start_mses"])
                        / np.maximum(1e-12, all_results[g]["std_memory"]["seed_start_mses"])
                    )
                    for g in gene_set
                ]
            )
            sp_seed_d = spearmanr(x_seeds, d_seeds)
            sp_seed_r = spearmanr(x_seeds, r_seeds)

            associations[f"memory_alpha{alpha_str}_{label}"] = {
                "spearman_delta_mse": float(sp_d.statistic),
                "spearman_delta_mse_p": float(sp_d.pvalue),
                "pearson_delta_mse": float(pe_d.statistic),
                "pearson_delta_mse_p": float(pe_d.pvalue),
                "spearman_log_mse_ratio": float(sp_r.statistic),
                "spearman_log_mse_ratio_p": float(sp_r.pvalue),
                "pearson_log_mse_ratio": float(pe_r.statistic),
                "pearson_log_mse_ratio_p": float(pe_r.pvalue),
                "seed_pooled_n": int(len(x_seeds)),
                "seed_pooled_spearman_delta_mse": float(sp_seed_d.statistic),
                "seed_pooled_spearman_delta_mse_p": float(sp_seed_d.pvalue),
                "seed_pooled_spearman_log_ratio": float(sp_seed_r.statistic),
                "seed_pooled_spearman_log_ratio_p": float(sp_seed_r.pvalue),
                "mean_delta_slow": float(
                    np.mean(
                        [
                            all_results[g][comp_key]["ens_mse"] - all_results[g]["std_memory"]["ens_mse"]
                            for g in SLOW_PROMOTERS
                        ]
                    )
                ),
                "mean_delta_fast": float(
                    np.mean(
                        [
                            all_results[g][comp_key]["ens_mse"] - all_results[g]["std_memory"]["ens_mse"]
                            for g in FAST_PROMOTERS
                        ]
                    )
                ),
            }

    elapsed = time.time() - t0
    payload = {
        "design_sha256": design_sha,
        "elapsed_seconds": elapsed,
        "summary": summary,
        "associations": associations,
        "by_promoter": all_results,
    }
    (OUT_DIR / "scores.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\nExperiment B completed in {elapsed:.1f}s", flush=True)
    print(
        f"Max complementarity |H - 1| = {max_comp_h_err:.2e}, max curve gap = {max_comp_curve_gap:.2e}",
        flush=True,
    )
    print("\n--- Pooled 6-promoter MSE ---", flush=True)
    for k, v in summary["pooled_6_promoter_mse"].items():
        print(
            f"  {k:20s}: 6-prom={v:.5f} | slow-4={summary['slow_4_promoter_mse'][k]:.5f} "
            f"| fast-2={summary['fast_2_promoter_mse'][k]:.5f} "
            f"| rate_span={summary['mean_rate_dynamic_range_6p'][k]:.2f}x",
            flush=True,
        )
    print("\n--- Per-promoter breakdown (MEMORY mode, alpha=0.8) ---", flush=True)
    for g in MSN2_PROMOTERS:
        h_val = all_results[g]["std_memory"]["diagnostics_by_alpha"]["0.8"]["H"]
        c_m = all_results[g]["constant"]["ens_mse"]
        cp_m = all_results[g]["comp_memory_a0.8"]["ens_mse"]
        st_m = all_results[g]["std_memory"]["ens_mse"]
        print(
            f"  {g:6s}: H={h_val:5.2f} (|log H|={abs(np.log(h_val)):.2f}) | "
            f"const={c_m:.4f} | comp={cp_m:.4f} | std={st_m:.4f} | delta={cp_m - st_m:+.4f}",
            flush=True,
        )
    print("\n--- Associations with |log H| ---", flush=True)
    for k, v in associations.items():
        if "6_primary" in k:
            print(
                f"  {k}: Spearman(Delta)={v['spearman_delta_mse']:.3f} (p={v['spearman_delta_mse_p']:.3g}), "
                f"Spearman(log ratio)={v['spearman_log_mse_ratio']:.3f}, "
                f"seed-pooled Spearman={v['seed_pooled_spearman_delta_mse']:.3f} "
                f"(p={v['seed_pooled_spearman_delta_mse_p']:.2e})",
                flush=True,
            )


if __name__ == "__main__":
    main()
