"""Score sealed Msn2 predictions and plot the full held pulse on each promoter."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from msn2_pulse_data import D, GENES, GRID, HELD, OBS, OUT, TRAIN, population, response, save_json, sha, stamp

LABEL = {"neural_rate_gw": "Neural-rate gW", "two_rate_gw": "Two-rate gW",
         "latent_ode": "Latent ODE", "source_mean": "Source mean", "dose_matched_mean": "Dose-matched mean"}
COLORS = ["#007D70", "#CE6430", "#7951A1", "#456688", "#8B7353"]
POST = OBS > HELD[0]


def mse(x):
    return float(np.mean(x ** 2))


def score():
    seal = json.loads((OUT / "prediction_seal.json").read_text())
    assert sha(OUT / "lock.json") == seal["protocol"]
    for name, digest in seal["sha256"].items():
        assert sha(OUT / name) == digest
    with np.load(OUT / "training.npz") as f:
        scale = f["scales"]
        tf = f["tf"]
        np.testing.assert_array_equal(f["train"], TRAIN)
        np.testing.assert_array_equal(f["held"], HELD)
    y = response(HELD) / scale
    target_cells = {g: population(g, HELD, "YFP_molecules", OBS)[1] for g in GENES}
    with np.load(OUT / "predictions.npz") as f:
        pred = {k: f[k] for k in LABEL}
    res = {}
    for model, values in pred.items():
        err = values - y
        assert values.shape == y.shape == (24, 7)
        row = {"post": mse(err[POST]), "early": mse(err[POST & (OBS <= 60)]),
               "late": mse(err[OBS > 60]), "by_promoter": dict(zip(GENES, np.mean(err[POST] ** 2, axis=0)))}
        if model in D["models"]:
            with np.load(OUT / f"final_{model}.npz") as f:
                row["seed_post"] = {s: mse((f[f"test_{s}"] - y)[POST]) for s in D["seeds"]}
                fine = np.mean([f[f"fine_{s}"] for s in D["seeds"]], axis=0)
                row["half_step_post"] = mse((fine - y)[POST])
                row["refinement_rmse"] = mse(fine - values) ** .5
                row["parameters"] = f[f"weights_{D['seeds'][0]}"].size
        res[model] = row
    save_json(OUT / "scores.json", dict(utc=stamp(), seal=sha(OUT / "prediction_seal.json"),
              results=res, held_cells=target_cells, source_response_scales=scale.tolist()))
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True, layout="constrained")
    ax = axes.flat[0]
    ax.plot(GRID, tf[-1], color="#252525", lw=2)
    ax.set_title("Measured nuclear Msn2")
    ax.set_ylabel("Activity / training peak")
    for j, gene in enumerate(GENES):
        ax = axes.flat[j + 1]
        ax.plot(OBS, y[:, j], "o", ms=3, color="#161616", label="Observed reporter", zorder=6)
        for (m, label), color in zip(LABEL.items(), COLORS):
            ax.plot(OBS, pred[m][:, j], lw=1.6, ls="--" if "mean" in m else "-", color=color, label=label)
        ax.set_title(gene)
    for ax in axes.flat:
        ax.axvspan(0, HELD[0], color="#DDE5ED", alpha=.45, zorder=-2)
        ax.axhline(0, lw=.45, color="#777777", zorder=-1)
        ax.set_xticks([0, 30, 60, 90, 120])
        ax.spines[["right", "top"]].set_visible(False)
    axes[1, 0].set_ylabel("Reporter change / training RMS")
    for ax in axes[1]:
        ax.set_xlabel("Minutes after pulse onset")
    handles, labels = axes.flat[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, frameon=False)
    fig.savefig(OUT / "held_pulse.png", dpi=165)
    plt.close(fig)
    for k, v in res.items():
        print(k, {f: round(v[f], 5) for f in ["post", "early", "late"]}, v.get("seed_post", {}))
    print("Neural wins by promoter", {k: sum(res["neural_rate_gw"]["by_promoter"][g] < v["by_promoter"][g]
          for g in GENES) for k, v in res.items() if k != "neural_rate_gw"}, flush=True)


if __name__ == "__main__":
    score()
