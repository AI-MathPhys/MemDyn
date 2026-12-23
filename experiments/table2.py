"""Read the two reported MSEs for each row in Table 2 from experiment scores."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def comparisons(results: Path):
    def scores(name):
        return json.loads((results / name / "scores.json").read_bytes())

    driven = scores("fair_open_loop")
    recurrent = scores("fair_closed_loop")
    ipsc = scores("hipsc_closed_loop")["summary"]

    # Use the named configurations and endpoints in the paper. Keep the
    # comparator fixed when evaluating reruns so differences are visible.
    rows = [
        ("Beijing, anchored", driven["beijing_air_quality"]["delta_u_4season"]["summary"],
         "loso_mse", "memdyn_additive", "cfc"),
        ("Traffic, 207 sensors", recurrent["metr_la_s207"]["summary"],
         "test_mse", "cl_memdyn_selfmem", "cl_local_const_selfmem"),
        ("Grid, double outage", recurrent["powergrid_ieee39"]["summary"],
         "double_n2_mse", "cl_memdyn_selfmem", "cl_local_const_selfmem"),
        ("Binance, 16 assets", driven["binance_contagion"]["full_16asset"],
         "aug_test_mse", "memdyn_additive", "dlinear"),
        ("Reddit, 24 communities", recurrent["reddit_nonoverlap"]["summary"],
         "nonoverlap_test_mse", "cl_memdyn_selfmem", "dlinear"),
        ("iPSC, unseen regulator", ipsc, "unseen_ko_mse", "cl_memdyn", "cl_selective_ssm"),
        ("CD4+ T cells, 48 h", recurrent["cd4t_gse314342"]["summary"],
         "unseen_tf_48h_mse", "cl_memdyn", "cl_ltc_coupled"),
        ("EMT withdrawal, top 30", driven["emt_gse147405"],
         "top30_withdrawal_mse", "memdyn", "depthwise_ssm_coop"),
        ("Yeast, ten pulse trains", driven["yeast_msn2_joint"]["models"],
         "ten_train_post_mse", "memdyn_sym", "coupled_adaptive"),
    ]
    for label, group, metric, model, comparator in rows:
        yield label, group[model][metric], comparator, group[comparator][metric]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    print(f"{'Task':25} {'MemDyn MSE':>10}  {'Comparator key':24} {'MSE':>8}")
    for label, value, key, other in comparisons(args.results):
        print(f"{label:25} {value:10.4f}  {key:24} {other:8.4f}")
