"""Lock the replication on disk before generating any network or model outcome."""
import json
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch
import numpy as np

import two_parent_data as prior
from mixed_memory_data import digest,dump
from cancelling_pulse_templates import make_schedule,amplitudes,candidates
from multiscale_gw_data import periodic_orbit

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/stage3/strength_swap_replication"
DESIGN=json.loads((OUT/"design.json").read_text())
MODELS=DESIGN["models"]
SIGMA=np.sqrt(2)*.015


def lock():
    config=OUT/"design.json"
    destination=OUT/"protocol_lock.json"
    inputs=["two_parent_data.py","multiscale_gw_data.py","directed_memory_data.py","mixed_memory_data.py",
            "phase_history_data.py","multiscale_gw_fit.py","phase_history_fit.py","directed_memory_models.py",
            "two_parent_fit.py","cancelling_pulse_templates.py","swap_replication_design.py"]
    source={n:digest(ROOT/"scripts"/n) for n in inputs}
    old_seeds=json.loads((prior.OUT/"design.json").read_text())["seeds"]
    assert not set(old_seeds)&set(DESIGN["seeds"])
    spec=dict(design_sha256=digest(config),prior_seeds=old_seeds,source=source)
    if destination.exists():
        saved=json.loads(destination.read_text())
        for k,v in spec.items(): assert saved[k]==v,k
    else:
        assert not (OUT/"data_freeze.json").exists()
        dump(destination,dict(locked_utc=datetime.now(timezone.utc).isoformat(),**spec))


def generate():
    lock()
    if not (OUT/"data_freeze.json").exists():
        with patch.object(prior,"OUT",OUT),patch.object(prior,"DESIGN",DESIGN):
            prior.generate()
    assert {int(p.stem) for p in (OUT/"source").glob("*.npz")}==set(DESIGN["seeds"])


def exact_library(curves,target):
    # Under simultaneous equal-duration clamps the true generator's six-hour
    # differential response scales exactly as tanh(amplitude) on each source.
    _,orders=candidates(target)
    gain=np.tanh(amplitudes(4))/np.tanh(.2)
    return np.array([curves[target,i,0]*gain[0]+curves[target,j,0]*gain[1] for i,j in orders]).reshape(10,2,30)


def verify_oracles():
    lock();orbit=periodic_orbit()
    rows=[]
    for seed in DESIGN["seeds"]:
        w=prior.network(seed)
        with np.load(OUT/"truth"/f"{seed}.npz") as a:
            curves=a["curves"]
            np.testing.assert_array_equal(w["parents"],a["parents"])
        actions=[make_schedule(j,0,4)[0] for j in range(6)]
        inputs=tuple(np.concatenate(parts) for parts in zip(*actions))
        _,direct=prior.simulate(w,inputs,np.repeat(orbit(np.array([.213])),len(inputs[0]),axis=0))
        errors=[]
        for j in range(6):
            physical=direct[21*j:21*(j+1),12:,j]
            errors.append(float(np.max(np.abs((physical[:20]-physical[20]).reshape(10,2,30)-exact_library(curves,j)))))
        assert max(errors)<2.e-7,(seed,max(errors))
        with np.load(OUT/"inputs"/f"{seed}.npz") as a:
            train_pairs={tuple(r[:2]) for r in prior.schedules(seed,"train")[1]}
            assert len(train_pairs)==12
            assert len(set(map(tuple,a["pairs"][a["unseen"]])))==3
            assert all((tuple(pair) not in train_pairs)==bool(unseen) for pair,unseen in zip(a["pairs"],a["unseen"]))
        rows.append(dict(seed=seed,n_targets=len(errors),max_error=max(errors)))
    dump(OUT/"oracle_audit.json",rows)
    print("Validated all targets. Maximum full-simulator discrepancy",max(r["max_error"] for r in rows))


if __name__=="__main__":
    import sys
    {"generate":generate,"oracle":verify_oracles}[sys.argv[1]]()

