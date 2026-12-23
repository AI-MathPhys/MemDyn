"""Score frozen interventional predictions against independent simulator probes."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from mixed_memory_data import OUT, PAIRS, digest, dump, probes, simulate
from score_directed_memory_pilot import metrics


def contrasts(trajectory, release):
    start = 10 if release else 0  # output time points are .2, .4, ..., 8
    return np.stack([(trajectory[2*k+1,start:,target] - trajectory[2*k,start:,target])/.2
                     for k, (_, target) in enumerate(PAIRS)])


def norm_rows(values):
    return np.sqrt(np.mean(values**2,axis=1))


def score(record, start, truth, inputs, scale, ground):
    delayed, support, common, step_true, tail_true = ground
    forecast = record[f"{start}_forecast"]
    step = contrasts(record[f"{start}_step"],False)
    tail = contrasts(record[f"{start}_release"],True)
    strength = norm_rows(step)
    tails = norm_rows(tail)
    # Fractional allocation at an exact tie avoids arbitrary node-index calls.
    def top_fraction(scores, budget):
        cutoff = np.sort(scores)[-budget]
        fraction = (budget - (scores>cutoff).sum())/(scores==cutoff).sum()
        return (scores>cutoff) + fraction*(scores==cutoff)
    top = top_fraction(strength,int(support.sum()))
    top_delayed = top_fraction(tails,int(delayed.sum()))
    unforced = ~np.any((inputs["U"] != 0)|inputs["C"],axis=1)
    result = metrics(forecast,truth["clean"],truth["noisy"],scale,unforced)
    families = np.array(inputs["families"])
    result["by_schedule_family"] = {f:float(np.mean(np.asarray(result["per_schedule"])[families==f])) for f in np.unique(families)}
    pred_delayed = tail[delayed]
    true_delayed = tail_true[delayed]
    energy = np.sum(true_delayed**2)
    result.update(
        edge_ap=float(average_precision_score(support,strength)),
        false_among_top9=float(np.sum(top[~support])),
        driver_pair_top9=float(np.sum(top[common])),
        driver_pair_rms=float(np.mean(strength[common])),
        driver_pair_values=strength[common].tolist(),
        delayed_ap=float(average_precision_score(delayed,tails)),
        false_among_top5_delayed=float(np.sum(top_delayed[~delayed])),
        tail_error_ratio=float(np.sum((true_delayed-pred_delayed)**2)/energy),
        tail_gain=float(np.sum(true_delayed*pred_delayed)/energy),
        tail_sign=float(np.mean(np.sign(true_delayed.mean(axis=1))==np.sign(pred_delayed.mean(axis=1)))),
        step_effect_rmse=float(np.sqrt(np.mean((step-step_true)**2))),
        edge_scores=strength.tolist(),tail_scores=tails.tolist(),
        delayed_relative_error_by_edge=(np.sum((true_delayed-pred_delayed)**2,axis=1)/np.sum(true_delayed**2,axis=1)).tolist()
    )
    return result


def read_archive(path):
    with np.load(path) as archive:
        return {key:archive[key] for key in archive}


def main():
    design = json.loads((OUT/"design.json").read_text())
    for name, folder in (("data_freeze.json",OUT),("fit_freeze.json",OUT/"fits"),
                         ("prediction_freeze.json",OUT/"predictions")):
        for path, expected in json.loads((OUT/name).read_text()).items():
            assert digest(folder/path) == expected
    worlds = []
    audits = []
    for seed in design["seeds"]:
        world = json.loads((OUT/"truth"/f"{seed}.json").read_text())
        support = np.array([world["adjacency"][j][i] != 0 for i,j in PAIRS])
        delayed = np.array([world["M"][j][i] != 0 for i,j in PAIRS])
        common = np.array([world["cause_loading"][i] != 0 and world["cause_loading"][j] != 0 for i,j in PAIRS])
        assert support.sum()==9 and delayed.sum()==5 and common.sum()==2 and not np.any(support&common)
        step = contrasts(simulate(world,probes(False)),False)
        tail = contrasts(simulate(world,probes(True)),True)
        # Independent adaptive solvers can differ at numerical roundoff even
        # when the paired mathematical trajectories coincide.
        assert np.array_equal(norm_rows(step)>1e-7,support)
        assert np.array_equal(norm_rows(tail)>1e-7,delayed)
        np.savez_compressed(OUT/"truth"/f"{seed}_probe_effects.npz",step=step,tail=tail)
        audits.append(dict(seed=seed,max_null_tail=float(np.max(norm_rows(tail)[~delayed])),
                           min_real_tail=float(np.min(norm_rows(tail)[delayed]))))
        truth = read_archive(OUT/"truth"/f"{seed}.npz")
        inputs = read_archive(OUT/"test_inputs"/f"{seed}.npz")
        with np.load(OUT/"train"/f"{seed}.npz") as archive:
            scale = archive["scale"]
        row = dict(seed=seed,planted_edges=np.flatnonzero(support).tolist(),delayed_edges=np.flatnonzero(delayed).tolist(),
                   common_pair=np.flatnonzero(common).tolist(),models={},alternative={})
        for model in design["models"]:
            record = read_archive(OUT/"predictions"/f"{model}_{seed}.npz")
            row["models"][model] = score(record,"selected",truth,inputs,scale,(delayed,support,common,step,tail))
            if model in ("instant","instant_driver"):
                assert np.max(np.abs(contrasts(record["selected_release"],True))) == 0.
            if "alternative_forecast" in record:
                row["alternative"][model] = score(record,"alternative",truth,inputs,scale,(delayed,support,common,step,tail))
        worlds.append(row)
    keys = ("mse","noisy_mse","unforced_mse","edge_ap","false_among_top9","driver_pair_top9","driver_pair_rms",
            "delayed_ap","false_among_top5_delayed","tail_error_ratio","tail_gain","tail_sign","step_effect_rmse")
    means = {m:{k:float(np.mean([w["models"][m][k] for w in worlds])) for k in keys} for m in design["models"]}
    dump(OUT/"scores.json",dict(means=means,worlds=worlds,pair_order=PAIRS,oracle=audits,score_code=digest(Path(__file__))))
    for model, values in means.items():
        print(model, {k:round(values[k],5) for k in ("mse","noisy_mse","edge_ap","driver_pair_top9","tail_error_ratio","tail_gain","delayed_ap")})


if __name__=="__main__":
    main()

