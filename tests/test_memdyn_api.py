"""Tests for the high-level `memdyn` public API, aliases, CLI, and experiment utilities."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import memdyn
from memdyn import (
    ClosedLoopMemDyn,
    ClosedLoopModelFamily,
    DynamicalModelFamily,
    MemDynModel,
    MemDynOrtho,
    build_stage_grid,
    compute_hysteresis_portrait,
)
from memdyn.cli import main as cli_main


def test_version_and_enum_aliases() -> None:
    assert isinstance(memdyn.__version__, str) and len(memdyn.__version__) > 0
    assert DynamicalModelFamily.MEMDYN.value == "memdyn"
    assert DynamicalModelFamily.MEMGRN is DynamicalModelFamily.MEMDYN
    assert DynamicalModelFamily("memdyn") is DynamicalModelFamily.MEMDYN
    assert DynamicalModelFamily("memgrn") is DynamicalModelFamily.MEMDYN
    assert DynamicalModelFamily("memgrn_ortho") is DynamicalModelFamily.MEMDYN_ORTHO
    assert ClosedLoopModelFamily.MEMDYN.value == "cl_memdyn"
    assert ClosedLoopModelFamily.MEMGRN is ClosedLoopModelFamily.MEMDYN
    assert ClosedLoopModelFamily("cl_memgrn") is ClosedLoopModelFamily.MEMDYN


def test_linear_hysteresis_gauge_invariance() -> None:
    p_lin = {
        "rate": np.array([[0.2, -0.5, 1.1]]),
        "rate_asym": np.array([[1.4, -1.2, 0.8]]),
        "out_proj": np.zeros((1, 3, 4)),
        "out_proj_asym": np.zeros((1, 3, 4)),
        "in_proj": np.zeros((3, 4)),
        "bias": np.zeros((4,)),
        "direct": np.zeros((1, 2)),
        "delayed": np.ones((1, 3, 2)),
    }
    port = compute_hysteresis_portrait(p_lin, rate_min=0.05, rate_max=5.0, time_unit_scale=10.0)
    np.testing.assert_allclose(port.hysteresis_ratio, [1.0], atol=1e-12)
    assert port.tau_on.shape == (1,) and port.tau_off.shape == (1,)
    assert port.curve_on.shape == (1, 41) and port.curve_off.shape == (1, 41)


def test_high_level_open_loop_ortho_and_closed_loop_api() -> None:
    rng = np.random.default_rng(12)
    u = rng.normal(0.0, 0.7, size=(6, 10, 3))
    y = np.zeros((6, 10, 2))
    w = rng.normal(0.0, 0.5, size=(3, 2))
    for t in range(1, 10):
        y[:, t] = 0.7 * y[:, t - 1] + 0.3 * np.tanh(u[:, t - 1]) @ w

    sg = build_stage_grid(u, substeps=2)
    assert sg.shape == (18, 6, 3, 3)

    # Open-loop MemDynModel
    m = MemDynModel(n_channels=2, hidden_width=4, cooperativity=True)
    m.fit(u[:4], y[:4], dt=0.25, substeps=2, val_data=(u[4:], y[4:]), seeds=(0,), reg_grid=(1e-3,), total_updates=20)
    pred = m.predict(u[4:], y0=y[4:, 0, :])
    assert pred.shape == (2, 10, 2) and np.all(np.isfinite(pred))
    eff = m.attribute(u[4:], y0=y[4:, 0, :])
    assert eff.shape == (3, 2, 10, 2) and np.all(np.isfinite(eff))
    iw = m.interaction_weights()
    assert iw["direct"].shape == (3, 2) and iw["total"].shape == (3, 2)
    port = m.hysteresis_portrait(dt_sim=0.02, max_model_time=20.0)
    assert port.hysteresis_ratio.shape == (3,) and np.all(np.isfinite(port.hysteresis_ratio))

    # MemDynOrtho with exact 0.0% Stage-1 drift
    ortho = MemDynOrtho(base_kwargs={"n_channels": 2, "hidden_width": 4}, latent_dim=4)
    ortho.fit(u[:4], y[:4], dt=0.25, substeps=2, val_data=(u[4:], y[4:]), seeds=(0,), reg_grid=(1e-3,), total_updates=12)
    assert ortho.base_model_ is not None
    p_s1 = ortho.predict_observed(u[4:], y0=y[4:, 0, :])
    p_base = ortho.base_model_.predict(u[4:], y0=y[4:, 0, :])
    np.testing.assert_allclose(p_s1, p_base, atol=1e-12)
    p_tot = ortho.predict(u[4:], y0=y[4:, 0, :])
    assert p_tot.shape == (2, 10, 2) and np.all(np.isfinite(p_tot))

    # ClosedLoopMemDyn
    n_g = 4
    ko = np.eye(n_g)
    ycl = rng.normal(0.0, 0.3, size=(n_g, 6, n_g))
    cl = ClosedLoopMemDyn(n_channels=2, hidden_width=4, hollow=True, self_memory=True)
    cl.fit(ycl, dt=0.2, substeps=2, ko_mask=ko, seeds=(0,), reg_grid=(1e-3,), total_updates=15)
    p_cl = cl.predict(ko[:2], y0=ycl[:2, 0, :])
    assert p_cl.shape == (2, 6, n_g) and np.all(np.isfinite(p_cl))
    assert cl.interaction_matrix.shape == (n_g, n_g)
    assert float(np.max(np.abs(np.diag(cl.interaction_matrix)))) == 0.0


def test_cli_self_check_and_experiment_dispatchers() -> None:
    assert cli_main(["--check"]) == 0
    repo_root = Path(__file__).resolve().parents[1]
    if not (repo_root / "experiments").is_dir():
        return
    env = {
        **os.environ,
        "PYTHONPATH": f"{repo_root / 'src'}{os.pathsep}{repo_root}",
    }
    r1 = subprocess.run(
        [sys.executable, "-m", "experiments.run_suite", "--list"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[reproduce]" in r1.stdout and "[core]" in r1.stdout
    r2 = subprocess.run(
        [sys.executable, "-m", "experiments.fetch_data", "--list"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "beijing_aq" in r2.stdout and "marson_cd4t" in r2.stdout
