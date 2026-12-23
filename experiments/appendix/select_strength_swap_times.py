"""Lock a common five-observation schedule using only the design networks."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mixed_memory_data import digest, dump
from swap_replication_design import OUT as TRAIN, candidates, exact_library
from swap_replication_score import verify


OUT = TRAIN.parent / "strength_swap_time_selection"
DESIGN = json.loads((OUT / "design.json").read_text())
MODELS = DESIGN["models"]
SIGMA = np.sqrt(2) * DESIGN["sd_per_arm"]


def read(path):
    return json.loads(path.read_text())


def utc():
    return datetime.now(timezone.utc).isoformat()


def lock(create=False):
    old = read(TRAIN / "design.json")
    assert old["seeds"] == DESIGN["design_seeds"] and old["models"] == MODELS
    assert set(old["seeds"]).isdisjoint(DESIGN["seeds"])
    assert len(set(DESIGN["seeds"])) == 16
    hashes = {n:digest(TRAIN/n) for n in ("design.json","protocol_lock.json","prediction_freeze.json","data_freeze.json","fit_freeze.json")}
    sources = {n:digest(Path(__file__).with_name(n)) for n in
               ("select_strength_swap_times.py","swap_replication_design.py","swap_replication_fit.py","swap_replication_score.py")}
    inputs = dict(design=digest(OUT/"design.json"), design_network_manifests=hashes, sources=sources)
    file = OUT / "protocol_lock.json"
    if not file.exists():
        assert create and not (OUT/"source").exists()
        dump(file, dict(locked_utc=utc(),**inputs))
    else:
        saved = read(file)
        assert all(saved[k]==v for k,v in inputs.items())


def check_selected():
    lock()
    selection = read(OUT/"selected_times.json")
    frozen = read(OUT/"schedule_freeze.json")
    assert digest(OUT/"selected_times.json") == frozen["selection_sha256"]
    assert selection["design_lock_sha256"] == digest(OUT/"protocol_lock.json")
    idx = selection["indices"]
    assert sorted(set(idx)) == idx and len(idx)==DESIGN["budget"] and 0<=idx[0]<=idx[-1]<DESIGN["grid_size"]
    return idx


def load_design_targets():
    verify(TRAIN/"data_freeze.json",TRAIN)
    verify(TRAIN/"prediction_freeze.json",TRAIN/"predictions")
    targets = []
    for seed in DESIGN["design_seeds"]:
        libs = []
        for model in MODELS:
            with np.load(TRAIN/"predictions"/f"{model}_{seed}.npz") as f:
                libs.append(f["library"].astype(float)/SIGMA)
        with np.load(TRAIN/"truth"/f"{seed}.npz") as f:
            for j,parents in enumerate(f["parents"]):
                pair = candidates(j)[0].index(tuple(sorted(parents)))
                targets.append((seed,j,pair,exact_library(f["curves"],j)/SIGMA, np.stack([a[:,j] for a in libs])))
    return targets


def candidate_accuracies(targets, selected, proposals, reference=False):
    # The squared-distance ordering is additive in time. Drop the observation's
    # squared norm, common to every candidate. Keep one orientation across records.
    totals = np.zeros((len(proposals),len(MODELS)))
    draws = DESIGN["selection_draws"]
    for seed, j, pair, ground, libs in targets:
        rng = np.random.default_rng([DESIGN["selection_noise_seed"],seed,j])
        for phase in range(4):
            for role in (0,1):
                z1,z2 = rng.standard_normal((2,draws,30))
                y1,y2 = z1+ground[pair,role], z2+ground[pair,1-role]
                for m in range(len(MODELS)):
                    first = libs[m,phase].reshape(20,30).T
                    second = libs[m,phase,:,::-1].reshape(20,30).T
                    per_time = (first**2+second**2)[:,None,:]-2*(y1.T[:,:,None]*first[:,None,:]+y2.T[:,:,None]*second[:,None,:])
                    if reference:
                        losses = per_time[selected].sum(axis=0,keepdims=True)
                    else:
                        losses = per_time[proposals]
                        if selected:
                            losses += per_time[selected].sum(axis=0)
                    best = np.minimum(losses[:,:,::2],losses[:,:,1::2])
                    tied = best <= best.min(axis=-1,keepdims=True)+1e-10
                    totals[:,m] += (tied[:,:,pair]/tied.sum(axis=-1)).sum(axis=-1)
    return totals / (len(targets)*8*draws)


def select():
    lock(create=True)
    if (OUT/"schedule_freeze.json").exists():
        check_selected()
        return
    assert not (OUT/"source").exists()
    targets = load_design_targets()
    selected, steps = [], []
    for step in range(DESIGN["budget"]):
        choices = [t for t in range(30) if t not in selected]
        acc = candidate_accuracies(targets,selected,choices)
        avg = acc.mean(axis=1)
        winner = np.flatnonzero(avg >= avg.max()-1e-12)[0]
        selected.append(choices[winner])
        steps.append(dict(added_index=choices[winner], candidates=choices, method_accuracy=acc.tolist()))
        print("Design-only step",step+1,"time",.2*(1+choices[winner]),"accuracy",avg[winner],flush=True)
    eq = candidate_accuracies(targets,DESIGN["reference_indices"],[0],reference=True)[0]
    idx = sorted(selected)
    output = dict(indices=idx,times=[round(DESIGN["step"]*(i+1),2) for i in idx],
                  design_lock_sha256=digest(OUT/"protocol_lock.json"),method_order=MODELS,
                  selected_train_accuracy=acc[winner].tolist(),even_train_accuracy=eq.tolist(),steps=steps)
    dump(OUT/"selected_times.json",output)
    dump(OUT/"schedule_freeze.json",dict(frozen_utc=utc(),selection_sha256=digest(OUT/"selected_times.json")))
    check_selected()


if __name__ == "__main__":
    if sys.argv[1:] == ["select"]:
        select()
    else:
        raise SystemExit("Use select")
