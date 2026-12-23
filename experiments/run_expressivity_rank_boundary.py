"""Experiment D: Testing the Rank-One Pairwise Expressivity Boundary (Proposition 4).

Directly tests the falsifiable expressivity prediction of Proposition 4 and Appendix A.10:
for any fixed pair of sources (i, k) and target j, the matrix of mixed production differences
    M_{m, n} = f_j(u_m, v_n) - f_j(u_m, 0) - f_j(0, v_n) + f_j(0, 0),  f_j = dy_j/dt + delta_j y_j
produced by Standard MemDyn (single pairwise summary h_bar_i * h_bar_k) has rank at most 1
even with adaptive rates and arbitrarily many private channels R.

Constructs synthetic open-loop two-source systems with true pairwise interaction kernels of
exact rank K_true in {1, 2, 4} (built from multi-timescale causal Erlang cascades) and compares:
  1. Standard MemDyn (R=3 private channels, Q=1 mean pairwise summary)
  2. Wide MemDyn (R=6 and R=12 private channels, Q=1 mean pairwise summary)
  3. Generalized Multi-Summary MemDyn (R=6 private channels, Q=2 and Q=4 learnable pairwise summaries)

Verifies:
  - Increasing private channels R (3 -> 6 -> 12) alone CANNOT break the Eckart-Young rank-1 floor.
  - Generalized multi-summary readouts with Q >= K_true break the floor and match rank K_true.
  - Exact singular value spectra confirm rank(M_hat) <= 1 for all Q=1 models vs rank Q for Q > 1.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=9")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.flatten_util import ravel_pytree  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memdyn.theory_identifiability import eckart_young_rank_k_relative_floor  # noqa: E402

OUT_DIR = ROOT / "output" / "reruns" / "expressivity_rank_boundary"


def _make_pulse_history(
    t_grid: np.ndarray,
    pulses: list[tuple[float, float, float]],
) -> np.ndarray:
    """Create smooth bounded pulse train u(t) from list of (t_start, t_end, amplitude)."""
    u = np.zeros_like(t_grid, dtype=np.float64)
    eps = 0.05
    for t0, t1, amp in pulses:
        on = 0.5 * (1.0 + np.tanh((t_grid - t0) / eps))
        off = 0.5 * (1.0 + np.tanh((t_grid - t1) / eps))
        u += amp * (on - off)
    return u


def _build_synthetic_rank_dataset(
    true_rank: int,
    seed: int,
    t_horizon: float = 4.0,
    dt: float = 0.08,
) -> dict:
    """Build open-loop two-source system with exact pairwise mixed-production rank K_true.

    Uses 4 causal two-stage MemDyn filters at separated timescales (rates 0.4, 1.2, 3.2, 8.5):
      - K_true = 1: single positive two-stage channel product (100% realizable by Standard MemDyn Q=1).
      - K_true = 2, 4: orthonormalized linear combinations of the 4 two-stage channels on the
        8x8 probe grid, yielding well-conditioned singular values (sigma_1 ~ ... ~ sigma_K)
        so the Eckart-Young rank-1 and rank-2 approximation floors are sharp and unambiguous.
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_horizon / dt))
    t_knots = np.arange(n_steps + 1, dtype=np.float64) * dt
    t_stage_0 = t_knots[:-1]
    t_stage_m = t_knots[:-1] + 0.5 * dt
    t_stage_1 = t_knots[1:]

    # Four well-separated two-stage filters (exact MemDyn filter class)
    basis_rates = np.array([0.45, 1.35, 3.60, 9.00], dtype=np.float64)

    def _two_stage_basis(u_batch_stages: np.ndarray) -> np.ndarray:
        n_st, bsz, _ = u_batch_stages.shape
        a_st = np.tanh(u_batch_stages)
        z = np.zeros((bsz, 4), dtype=np.float64)
        h = np.zeros((bsz, 4), dtype=np.float64)
        out = [h.copy()]
        r = basis_rates[None, :]
        for st in range(n_st):
            a0, am, a1 = a_st[st, :, 0:1], a_st[st, :, 1:2], a_st[st, :, 2:3]
            kz1, kh1 = r * (a0 - z), r * (z - h)
            z2, h2 = z + 0.5 * dt * kz1, h + 0.5 * dt * kh1
            kz2, kh2 = r * (am - z2), r * (z2 - h2)
            z3, h3 = z + 0.5 * dt * kz2, h + 0.5 * dt * kh2
            kz3, kh3 = r * (am - z3), r * (z3 - h3)
            z4, h4 = z + dt * kz3, h + dt * kh3
            kz4, kh4 = r * (a1 - z4), r * (z4 - h4)
            z = z + (dt / 6.0) * (kz1 + 2.0 * kz2 + 2.0 * kz3 + kz4)
            h = h + (dt / 6.0) * (kh1 + 2.0 * kh2 + 2.0 * kh3 + kh4)
            out.append(h.copy())
        return np.stack(out, axis=1)  # (B, T, 4)

    probe_specs = [
        [(0.05, 0.55, 1.2)],
        [(0.55, 1.05, 1.2)],
        [(1.05, 1.55, 1.2)],
        [(1.55, 2.05, 1.2)],
        [(2.05, 2.55, 1.2)],
        [(2.55, 3.05, 1.2)],
        [(3.05, 3.55, 1.2)],
        [(3.45, 3.95, 1.2)],
    ]
    n_probe = len(probe_specs)
    probe_st = np.zeros((n_steps, n_probe, 3), dtype=np.float64)
    for m, p_list in enumerate(probe_specs):
        probe_st[:, m, 0] = _make_pulse_history(t_stage_0, p_list)
        probe_st[:, m, 1] = _make_pulse_history(t_stage_m, p_list)
        probe_st[:, m, 2] = _make_pulse_history(t_stage_1, p_list)

    # Compute QR orthonormalization of the 4 two-stage channel responses on the 8 probe histories at t=T
    h_probe_end = _two_stage_basis(probe_st)[:, -1, :]  # (8, 4)
    _q_mat, r_mat = np.linalg.qr(h_probe_end)
    # Transform matrix T = R^{-1} maps raw two-stage basis h(t) -> orthonormal probe modes s(t) = h(t) @ T
    t_ortho = np.linalg.inv(r_mat)  # (4, 4)

    if true_rank == 1:
        # Pure positive mean of two-stage channels (100% realizable by Standard MemDyn Q=1)
        mix_mat = np.zeros((4, 1), dtype=np.float64)
        mix_mat[:, 0] = np.array([0.0, 1.0, 0.0, 0.0])
        pair_w = np.array([1.8], dtype=np.float64)
    elif true_rank == 2:
        mix_mat = t_ortho[:, :2] * 0.85
        pair_w = np.array([1.2, -1.2], dtype=np.float64)
    elif true_rank == 4:
        mix_mat = t_ortho[:, :4] * 0.70
        pair_w = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported rank {true_rank}")

    w_lin_0 = np.array([0.20, 0.25, -0.15, 0.0])
    w_lin_1 = np.array([0.0, -0.20, 0.25, 0.15])

    def _eval_true_production(u0_st: np.ndarray, u1_st: np.ndarray) -> np.ndarray:
        f0 = _two_stage_basis(u0_st)
        f1 = _two_stage_basis(u1_st)
        lin = f0 @ w_lin_0 + f1 @ w_lin_1
        s0 = f0 @ mix_mat  # (B, T, K_true)
        s1 = f1 @ mix_mat
        pair = np.sum((s0 * s1) * pair_w[None, None, :], axis=-1)
        return lin + pair

    def _sample_random_stages(n_batch: int) -> tuple[np.ndarray, np.ndarray]:
        u0_s = np.zeros((n_steps, n_batch, 3), dtype=np.float64)
        u1_s = np.zeros((n_steps, n_batch, 3), dtype=np.float64)
        for b in range(n_batch):
            for s_idx, arr in enumerate((u0_s, u1_s)):
                n_p = int(rng.integers(1, 4))
                pulses = []
                for _ in range(n_p):
                    t_s = float(rng.uniform(0.0, 3.4))
                    dur = float(rng.uniform(0.25, 1.0))
                    amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.4))
                    pulses.append((t_s, min(t_horizon, t_s + dur), amp))
                if b < n_batch // 6 and s_idx == 1:
                    pulses = []
                elif n_batch // 6 <= b < n_batch // 3 and s_idx == 0:
                    pulses = []
                arr[:, b, 0] = _make_pulse_history(t_stage_0, pulses)
                arr[:, b, 1] = _make_pulse_history(t_stage_m, pulses)
                arr[:, b, 2] = _make_pulse_history(t_stage_1, pulses)
        return u0_s, u1_s

    zero_1 = np.zeros((n_steps, 1, 3), dtype=np.float64)
    f_00 = _eval_true_production(zero_1, zero_1)[0, -1]
    f_u0 = _eval_true_production(probe_st, np.zeros_like(probe_st))[:, -1]
    f_0v = _eval_true_production(np.zeros_like(probe_st), probe_st)[:, -1]
    u_grid = np.repeat(probe_st, n_probe, axis=1)
    v_grid = np.tile(probe_st, (1, n_probe, 1))
    f_uv = _eval_true_production(u_grid, v_grid)[:, -1].reshape(n_probe, n_probe)
    m_true = f_uv - f_u0[:, None] - f_0v[None, :] + f_00

    u0_tr, u1_tr = _sample_random_stages(64)
    u0_va, u1_va = _sample_random_stages(24)
    f_tr = _eval_true_production(u0_tr, u1_tr)
    f_va = _eval_true_production(u0_va, u1_va)

    return {
        "true_rank": true_rank,
        "dt": dt,
        "n_steps": n_steps,
        "train_u": np.stack([u0_tr, u1_tr], axis=2).astype(np.float32),
        "train_f": f_tr.astype(np.float32),
        "val_u": np.stack([u0_va, u1_va], axis=2).astype(np.float32),
        "val_f": f_va.astype(np.float32),
        "probe_st": probe_st,
        "m_true": m_true,
    }


def _make_init_theta(n_channels: int, n_summaries: int, seed: int):
    rng = np.random.default_rng(seed)
    hidden_w = 4
    base_rates = np.linspace(0.5, 6.0, n_channels)
    rate_logits = np.log((base_rates - 0.05) / (14.0 - base_rates)).astype(np.float32)
    d: dict[str, jnp.ndarray] = {
        "direct": jnp.asarray(rng.normal(0.0, 0.05, size=(2,)), dtype=jnp.float32),
        "delayed": jnp.asarray(rng.normal(0.0, 0.05, size=(2, n_channels)), dtype=jnp.float32),
        "rate_up": jnp.asarray(np.broadcast_to(rate_logits, (2, n_channels)).copy(), dtype=jnp.float32),
        "rate_dn": jnp.asarray(np.broadcast_to(rate_logits, (2, n_channels)).copy(), dtype=jnp.float32),
        "in_proj": jnp.asarray(rng.normal(0.0, 0.6, size=(3, hidden_w)), dtype=jnp.float32),
        "bias": jnp.asarray(rng.normal(0.0, 0.2, size=(hidden_w,)), dtype=jnp.float32),
        "out_up": jnp.zeros((2, n_channels, hidden_w), dtype=jnp.float32),
        "out_dn": jnp.zeros((2, n_channels, hidden_w), dtype=jnp.float32),
        "gamma": jnp.asarray(rng.normal(0.0, 0.3, size=(n_summaries,)), dtype=jnp.float32),
    }
    if n_summaries > 1:
        d["summary_w"] = jnp.asarray(
            rng.normal(0.0, 0.4, size=(2, n_summaries, n_channels)), dtype=jnp.float32
        )
    return ravel_pytree(d)


def _build_pmap_trainer(n_channels: int, n_summaries: int, dt: float = 0.08, total_updates: int = 1000):
    th0, unpack = _make_init_theta(n_channels, n_summaries, seed=0)
    n_params = int(len(th0))

    def forward_prod(theta: jnp.ndarray, u_stages: jnp.ndarray) -> jnp.ndarray:
        p = unpack(theta)
        a_stages = jnp.tanh(u_stages)

        def rhs(state, a_val):
            z, h = state
            hid = jnp.tanh(
                p["bias"][None, None, None, :]
                + a_val[:, :, None, None] * p["in_proj"][0]
                + z[:, :, :, None] * p["in_proj"][1]
                + h[:, :, :, None] * p["in_proj"][2]
            )
            lu = 0.05 + 13.95 * jax.nn.sigmoid(p["rate_up"] + jnp.sum(hid * p["out_up"], axis=-1))
            ld = 0.05 + 13.95 * jax.nn.sigmoid(p["rate_dn"] + jnp.sum(hid * p["out_dn"], axis=-1))
            return lu * (a_val[:, :, None] - z), ld * (z - h)

        def prod_at(a_val, h):
            lin = jnp.sum(a_val * p["direct"][None, :], axis=-1) + jnp.sum(
                h * p["delayed"][None, :, :], axis=(1, 2)
            )
            if n_summaries == 1:
                hb = jnp.mean(h, axis=-1)
                pair = p["gamma"][0] * hb[:, 0] * hb[:, 1]
            else:
                s_sum = jnp.einsum("bsr,sqr->bsq", h, p["summary_w"])
                pair = jnp.sum(p["gamma"][None, :] * s_sum[:, 0, :] * s_sum[:, 1, :], axis=-1)
            return lin + pair

        def advance(state, a_step_3):
            a0, am, a1 = a_step_3[..., 0], a_step_3[..., 1], a_step_3[..., 2]
            k1 = rhs(state, a0)
            k2 = rhs((state[0] + 0.5 * dt * k1[0], state[1] + 0.5 * dt * k1[1]), am)
            k3 = rhs((state[0] + 0.5 * dt * k2[0], state[1] + 0.5 * dt * k2[1]), am)
            k4 = rhs((state[0] + dt * k3[0], state[1] + dt * k3[1]), a1)
            z_nxt = state[0] + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            h_nxt = state[1] + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            return (z_nxt, h_nxt), prod_at(a1, h_nxt)

        bsz = a_stages.shape[1]
        z0 = jnp.zeros((bsz, 2, n_channels), dtype=theta.dtype)
        f0 = prod_at(a_stages[0, :, :, 0], z0)
        _, f_rest = jax.lax.scan(advance, (z0, z0), a_stages)
        return jnp.concatenate([f0[None, :], f_rest], axis=0).T

    def train_one(th_init, tr_u, tr_f, va_u, va_f, probe_u):
        def loss_fn(th):
            pred = forward_prod(th, tr_u)
            return jnp.mean((pred - tr_f) ** 2) + 1e-6 * jnp.mean(th**2)

        def body(i, carry):
            th, m, v = carry
            g = jax.grad(loss_fn)(th)
            g = g * jnp.minimum(1.0, 4.0 / (jnp.linalg.norm(g) + 1e-9))
            step = i + 1
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * (g * g)
            lr = 0.001 + 0.015 * 0.5 * (1.0 + jnp.cos(jnp.pi * step / total_updates))
            th = th - lr * (m / (1.0 - 0.9**step)) / (jnp.sqrt(v / (1.0 - 0.999**step)) + 1e-8)
            return th, m, v

        th_fin, _, _ = jax.lax.fori_loop(
            0, total_updates, body, (th_init, jnp.zeros_like(th_init), jnp.zeros_like(th_init))
        )
        va_mse = jnp.mean((forward_prod(th_fin, va_u) - va_f) ** 2)
        f_probe = forward_prod(th_fin, probe_u)[:, -1]
        return th_fin, va_mse, f_probe

    n_dev = len(jax.devices())
    if n_dev >= 9:
        runner = jax.pmap(train_one, in_axes=(0, 0, 0, 0, 0, None))
        use_pmap = True
    else:
        runner = jax.jit(train_one)
        use_pmap = False
    return runner, use_pmap, n_params


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ranks = [1, 2, 4]
    seeds = [101, 202, 303]
    model_specs: list[tuple[str, int, int]] = [
        ("memdyn_R3_Q1", 3, 1),
        ("memdyn_R6_Q1", 6, 1),
        ("memdyn_R12_Q1", 12, 1),
        ("memdyn_gen_R6_Q2", 6, 2),
        ("memdyn_gen_R6_Q4", 6, 4),
    ]

    design = {
        "benchmark": "rank_one_pairwise_expressivity_boundary_proposition4",
        "true_ranks": ranks,
        "seeds": seeds,
        "models": [{"name": n, "n_channels": r, "n_summaries": q} for n, r, q in model_specs],
        "probe_grid_size": 8,
    }
    design_bytes = (json.dumps(design, indent=2) + "\n").encode("utf-8")
    design_sha = hashlib.sha256(design_bytes).hexdigest()
    (OUT_DIR / "design_lock.json").write_bytes(design_bytes)

    datasets = {k: _build_synthetic_rank_dataset(true_rank=k, seed=5000 + k) for k in ranks}
    by_rank: dict[str, dict] = {
        str(k): {
            "true_singular_values": np.linalg.svd(datasets[k]["m_true"], compute_uv=False).tolist(),
            "eckart_young_rank1_floor": eckart_young_rank_k_relative_floor(datasets[k]["m_true"], 1),
            "eckart_young_rank2_floor": eckart_young_rank_k_relative_floor(datasets[k]["m_true"], 2),
            "models": {},
        }
        for k in ranks
    }

    probe_st = datasets[1]["probe_st"]
    n_probe = probe_st.shape[1]
    zeros_p = np.zeros_like(probe_st)
    zero_1 = np.zeros((probe_st.shape[0], 1, 2, 3), dtype=np.float32)
    u_only = np.stack([probe_st, zeros_p], axis=2).astype(np.float32)
    v_only = np.stack([zeros_p, probe_st], axis=2).astype(np.float32)
    uv_grid = np.stack(
        [np.repeat(probe_st, n_probe, axis=1), np.tile(probe_st, (1, n_probe, 1))], axis=2
    ).astype(np.float32)
    probe_all_j = jnp.asarray(np.concatenate([zero_1, u_only, v_only, uv_grid], axis=1))

    # Stack all 9 (rank, seed) tasks along axis 0 for 9-device pmap
    task_pairs = [(k, sd) for k in ranks for sd in seeds]
    tr_u_9 = jnp.stack([jnp.asarray(datasets[k]["train_u"]) for k, _ in task_pairs], axis=0)
    tr_f_9 = jnp.stack([jnp.asarray(datasets[k]["train_f"]) for k, _ in task_pairs], axis=0)
    va_u_9 = jnp.stack([jnp.asarray(datasets[k]["val_u"]) for k, _ in task_pairs], axis=0)
    va_f_9 = jnp.stack([jnp.asarray(datasets[k]["val_f"]) for k, _ in task_pairs], axis=0)

    print(f"JAX host devices: {len(jax.devices())}", flush=True)
    for m_name, r_ch, q_sum in model_specs:
        tm = time.time()
        runner, use_pmap, n_params = _build_pmap_trainer(r_ch, q_sum, dt=0.08, total_updates=1000)
        th_9 = jnp.stack([_make_init_theta(r_ch, q_sum, sd)[0] for _, sd in task_pairs], axis=0)
        if use_pmap:
            _, va_9, fp_9 = runner(th_9, tr_u_9, tr_f_9, va_u_9, va_f_9, probe_all_j)
            va_np = np.asarray(va_9, dtype=np.float64)
            fp_np = np.asarray(fp_9, dtype=np.float64)
        else:
            va_list, fp_list = [], []
            for i in range(len(task_pairs)):
                _, v_i, f_i = runner(th_9[i], tr_u_9[i], tr_f_9[i], va_u_9[i], va_f_9[i], probe_all_j)
                va_list.append(float(v_i))
                fp_list.append(np.asarray(f_i, dtype=np.float64))
            va_np = np.asarray(va_list, dtype=np.float64)
            fp_np = np.stack(fp_list, axis=0)

        print(f"  Finished {m_name} (R={r_ch}, Q={q_sum}) in {time.time() - tm:.1f}s", flush=True)

        for r_idx, k_true in enumerate(ranks):
            m_true = datasets[k_true]["m_true"]
            ey1 = by_rank[str(k_true)]["eckart_young_rank1_floor"]
            runs = []
            for s_idx in range(len(seeds)):
                flat_idx = r_idx * len(seeds) + s_idx
                row = fp_np[flat_idx]
                f00_h = row[0]
                fu0_h = row[1 : 1 + n_probe]
                f0v_h = row[1 + n_probe : 1 + 2 * n_probe]
                fuv_h = row[1 + 2 * n_probe :].reshape(n_probe, n_probe)
                m_hat = fuv_h - fu0_h[:, None] - f0v_h[None, :] + f00_h
                svals_h = np.linalg.svd(m_hat, compute_uv=False)
                rel_err = float(np.linalg.norm(m_hat - m_true) / max(1e-12, np.linalg.norm(m_true)))
                s2_s1 = float(svals_h[1] / max(1e-12, svals_h[0]))
                runs.append(
                    {
                        "val_prod_mse": float(va_np[flat_idx]),
                        "mixed_matrix_mse": float(np.mean((m_hat - m_true) ** 2)),
                        "mixed_matrix_rel_frob_err": rel_err,
                        "sigma2_over_sigma1": s2_s1,
                        "numerical_rank": int(np.sum(svals_h > 1e-4 * max(1e-12, svals_h[0]))),
                        "singular_values": svals_h.tolist(),
                    }
                )

            best_run = min(runs, key=lambda x: x["val_prod_mse"])
            rel_errs = np.array([x["mixed_matrix_rel_frob_err"] for x in runs], dtype=np.float64)
            mses = np.array([x["mixed_matrix_mse"] for x in runs], dtype=np.float64)
            s2_ratios = np.array([x["sigma2_over_sigma1"] for x in runs], dtype=np.float64)

            if q_sum == 1:
                if float(np.max(s2_ratios)) > 1e-4:
                    raise AssertionError(f"Q=1 model {m_name} violated rank-1 bound: {s2_ratios}")
                if float(np.min(rel_errs)) + 1e-4 < ey1:
                    raise AssertionError(f"Q=1 model {m_name} beat Eckart-Young floor: {rel_errs} < {ey1}")

            by_rank[str(k_true)]["models"][m_name] = {
                "n_channels": r_ch,
                "n_summaries": q_sum,
                "n_params": n_params,
                "best_val_rel_frob_err": best_run["mixed_matrix_rel_frob_err"],
                "rel_frob_err_mean": float(np.mean(rel_errs)),
                "rel_frob_err_se": float(np.std(rel_errs, ddof=1) / np.sqrt(len(rel_errs))),
                "mixed_mse_mean": float(np.mean(mses)),
                "mixed_mse_se": float(np.std(mses, ddof=1) / np.sqrt(len(mses))),
                "max_sigma2_over_sigma1": float(np.max(s2_ratios)),
                "best_numerical_rank": best_run["numerical_rank"],
                "best_singular_values": best_run["singular_values"],
            }

    elapsed = time.time() - t0
    payload = {
        "design_sha256": design_sha,
        "elapsed_seconds": elapsed,
        "by_true_rank": by_rank,
    }
    (OUT_DIR / "scores.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\nExperiment D completed in {elapsed:.1f}s", flush=True)
    for k_str, info in by_rank.items():
        print(
            f"\n--- True rank K={k_str} "
            f"(Eckart-Young rank-1 floor = {info['eckart_young_rank1_floor']:.4f}, "
            f"rank-2 floor = {info['eckart_young_rank2_floor']:.4f}) ---",
            flush=True,
        )
        for m_name, m_res in info["models"].items():
            print(
                f"  {m_name:18s}: rel_frob={m_res['rel_frob_err_mean']:.4f} +/- {m_res['rel_frob_err_se']:.4f} | "
                f"s2/s1={m_res['max_sigma2_over_sigma1']:.2e} | num_rank={m_res['best_numerical_rank']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
