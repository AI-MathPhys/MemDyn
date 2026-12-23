"""End-to-end reproducibility tests verifying archived SHA-256 receipts and live replays."""

import json
from pathlib import Path
import sys

import numpy as np

from memdyn import ClosedLoopModelFamily, DynamicalModelFamily

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from reproduce_all import (  # noqa: E402
    sha256_variants,
    verify_msn2_frozen_readout_replay,
    verify_single_pulse_midpoint_replay,
)


def test_archived_model_identifiers() -> None:
    results = ROOT / "results"
    for suite, family in (
        ("cyclic_double_ko", ClosedLoopModelFamily),
        ("macrophage_multitf", DynamicalModelFamily),
        ("nfkb_ortho", DynamicalModelFamily),
    ):
        design = json.loads((results / suite / "design_lock.json").read_bytes())
        scores = json.loads((results / suite / "scores.json").read_bytes())
        for key in design["models"]:
            assert family(key).value == key
            assert key in scores["summary"]

    with np.load(results / "trajectory_examples.npz") as curves:
        assert curves[f"cyc_{ClosedLoopModelFamily.MEMDYN.value}"].shape == curves["cyc_t_dense"].shape
        assert curves[f"peak_{DynamicalModelFamily.MEMDYN.value}"].shape == curves["peak_t"].shape


def test_msn2_replays_and_scores() -> None:
    stage3 = ROOT / "results" / "stage3"
    six = json.loads((stage3 / "msn2_six_promoter_rates" / "scores.json").read_text())
    audit = json.loads((stage3 / "msn2_six_promoter_rates" / "audit.json").read_text())
    assert audit["scores"] in sha256_variants(
        stage3 / "msn2_six_promoter_rates" / "scores.json"
    )

    means = [
        np.mean([six["results"][g][m]["mse"] for g in six["genes"]])
        for m in ("constant", "activity", "memory", "both")
    ]
    np.testing.assert_allclose(
        means, [0.264209, 0.072538, 0.022801, 0.035050], rtol=5e-5
    )

    assert verify_msn2_frozen_readout_replay(stage3) < 5e-6
    assert verify_single_pulse_midpoint_replay(stage3) < 5e-6


def test_biology_scores() -> None:
    j_dir = ROOT / "results" / "msn2_joint_and_cross_readout"
    j_res = json.loads((j_dir / "scores.json").read_text())
    assert j_res["design_sha256"] in sha256_variants(j_dir / "design_lock.json")
    assert (
        j_res["cross_readout_2x2"]["local_const"]["memory"]
        < 0.25 * j_res["cross_readout_2x2"]["local_const"]["constant"]
    )

    mac_dir = ROOT / "results" / "macrophage_multitf"
    mac = json.loads((mac_dir / "scores.json").read_text())
    assert mac["design_sha256"] in sha256_variants(mac_dir / "design_lock.json")
    assert (
        mac["summary"]["memdyn"]["regulator_attribution_auroc"]
        > mac["summary"]["ltc_coupled"]["regulator_attribution_auroc"]
    )

    hipsc_dir = ROOT / "results" / "hipsc_closed_loop"
    hipsc = json.loads((hipsc_dir / "scores.json").read_text())
    assert hipsc["design_sha256"] in sha256_variants(hipsc_dir / "design_lock.json")
    assert (
        hipsc["summary"]["cl_memdyn"]["unseen_ko_mse"]
        < hipsc["summary"]["renge"]["unseen_ko_mse"]
    )

    ortho_dir = ROOT / "results" / "nfkb_ortho"
    ortho = json.loads((ortho_dir / "scores.json").read_text())
    assert ortho["design_sha256"] in sha256_variants(ortho_dir / "design_lock.json")
    assert (
        ortho["summary"]["memdyn_ortho"]["mean_post_mse"]
        < ortho["summary"]["memdyn"]["mean_post_mse"]
    )


def test_controlled_experiments() -> None:
    cyc_dir = ROOT / "results" / "cyclic_double_ko"
    cyc = json.loads((cyc_dir / "scores.json").read_text())
    assert cyc["design_sha256"] in sha256_variants(cyc_dir / "design_lock.json")
    assert (
        cyc["summary"]["cl_memdyn"]["double_ko_mse"]
        < 0.35 * cyc["summary"]["cl_selective_ssm"]["double_ko_mse"]
    )
    assert cyc["summary"]["cl_memdyn"]["graph_ap"] > 0.88

    sens_dir = ROOT / "results" / "sensitivity_ablations"
    sens = json.loads((sens_dir / "scores.json").read_text())
    assert sens["design_sha256"] in sha256_variants(sens_dir / "design_lock.json")
    assert (
        sens["summary"]["channels"]["R=5"]["memdyn"]["test_mse"]
        < sens["summary"]["channels"]["R=1"]["memdyn"]["test_mse"]
    )


def test_cross_domain_portraits() -> None:
    port_dir = ROOT / "results" / "cross_domain_portraits"
    port = json.loads((port_dir / "scores.json").read_text())
    assert port["design_sha256"] in sha256_variants(port_dir / "design_lock.json")
    assert port["linear_two_stage_gauge_invariance_error"] < 1e-14
    assert abs(port["metr_la_s64_minutes"]["mean_hysteresis_ratio"] - 1.0) < 1e-3
    assert port["yeast_msn2_minutes"]["slow_over_fast_tau_off_ratio"] > 1.5
    assert port["beijing_air_quality_hours"]["mean_hysteresis_ratio"] > 1.5


def test_matched_suites() -> None:
    fol_dir = ROOT / "results" / "fair_open_loop"
    fol = json.loads((fol_dir / "scores.json").read_text())
    assert fol["design_sha256"] in sha256_variants(fol_dir / "design_lock.json")
    additive = fol["multitf_24world"]["additive"]["means"]
    cooperative = fol["multitf_24world"]["cooperative"]["means"]
    assert additive["memdyn"]["test_mse"] < additive["coupled_adaptive"]["test_mse"]
    assert cooperative["memdyn"]["attribution_rmse"] < cooperative["ltc_coupled"]["attribution_rmse"]
    assert (
        fol["beijing_air_quality"]["delta_u_4season"]["summary"]["memdyn_additive"]["loso_mse"]
        < fol["beijing_air_quality"]["delta_u_4season"]["summary"]["dlinear"]["loso_mse"]
    )
    assert (
        fol["partial_obs_6of8"]["summary"]["memdyn_ortho_2stage"]["full_model_gt_attr_rmse"]
        < fol["partial_obs_6of8"]["summary"]["memdyn_unproj"]["full_model_gt_attr_rmse"]
    )
    assert (
        fol["ltc_and_dssm_separation"]["memdyn_matched"]["delayed_peak_post_mse"]
        < 0.5 * fol["ltc_and_dssm_separation"]["ltc_local_matched"]["delayed_peak_post_mse"]
    )
    assert (
        fol["binance_contagion"]["partial_14alt"]["memdyn_ortho"]["aug_test_mse"]
        < fol["binance_contagion"]["partial_14alt"]["latent_ode"]["aug_test_mse"]
    )

    fcl_dir = ROOT / "results" / "fair_closed_loop"
    fcl = json.loads((fcl_dir / "scores.json").read_text())
    assert fcl["design_sha256"] in sha256_variants(fcl_dir / "design_lock.json")
    m207_fair = fcl["metr_la_s207"]["summary"]
    assert m207_fair["cl_memdyn_selfmem"]["test_mse"] == min(v["test_mse"] for v in m207_fair.values())
    assert m207_fair["cl_memdyn_selfmem"]["mem_params"] < 0.06 * m207_fair["cl_coupled_adaptive"]["mem_params"]
    assert fcl["powergrid_ieee39"]["summary"]["cl_memdyn_selfmem"]["double_n2_mse"] < 0.027
    assert fcl["powergrid_ieee39"]["summary"]["cl_memdyn_selfmem"]["graph_auroc"] > 0.89
    assert not fcl["cd4t_gse314342"]["summary"]["renge_graph_only"]["forecast_supported"]
    assert fcl["cd4t_gse314342"]["summary"]["cl_memdyn"]["collectri_colnorm_ap_over_random"] > 1.2
