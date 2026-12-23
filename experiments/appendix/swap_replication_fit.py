"""Refit the registered architectures and freeze out-of-sample candidate libraries."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import multiscale_gw_fit as bank
from mixed_memory_data import digest,dump
from swap_replication_design import OUT,DESIGN,MODELS,lock,make_schedule


def verify(manifest,folder):
    for name,sha in json.loads(manifest.read_text()).items():
        assert digest(folder/name)==sha,name


def train():
    lock()
    # The source data generator also records the sealed scoring arrays. The
    # optimizer reads only train/validation arrays from the source directory.
    source_manifest=json.loads((OUT/"data_freeze.json").read_text())
    for name,sha in source_manifest.items():
        if name.startswith("source") or name=="design.json":
            assert digest(OUT/name)==sha
    code=dict(runner=digest(Path(__file__)),lock=digest(OUT/"protocol_lock.json"),data=digest(OUT/"data_freeze.json"),
              core=digest(bank.core.TWIN/"src/nonmarkov/phase_type.py"))
    checkpoint=OUT/"fit_inputs.json"
    if checkpoint.exists(): assert code==json.loads(checkpoint.read_text())
    else: dump(checkpoint,code)
    if (OUT/"fit_freeze.json").exists():
        verify(OUT/"fit_freeze.json",OUT/"fits");return
    with patch.object(bank,"OUT",OUT):
        for model in MODELS:
            chunk,paired,_=bank.compiled(model)
            for seed in DESIGN["seeds"]:
                destination=OUT/"fits"/f"{model}_{seed}"
                if not (destination.with_suffix(".npz").exists() and destination.with_suffix(".json").exists()):
                    bank.fit(model,seed,chunk,paired)
    paths=sorted((OUT/"fits").iterdir())
    assert len(paths)==2*len(MODELS)*len(DESIGN["seeds"])
    dump(OUT/"fit_freeze.json",{p.name:digest(p) for p in paths})


def predict():
    lock()
    assert json.loads((OUT/"fit_inputs.json").read_text())["runner"]==digest(Path(__file__))
    verify(OUT/"fit_freeze.json",OUT/"fits")
    if (OUT/"prediction_freeze.json").exists():
        verify(OUT/"prediction_freeze.json",OUT/"predictions");return
    # Build every target x possible ordered source assignment and one null per target.
    schedules=[make_schedule(j,0,4)[0] for j in range(6)]
    probe=tuple(np.concatenate(parts) for parts in zip(*schedules))
    targets=np.repeat(np.arange(6),21)
    for model in MODELS:
        _,paired,run=bank.compiled(model)
        for seed in DESIGN["seeds"]:
            with np.load(OUT/"fits"/f"{model}_{seed}.npz") as f,np.load(OUT/"source"/f"{seed}.npz") as src,np.load(OUT/"inputs"/f"{seed}.npz") as inp:
                theta=f["theta"];h=inp["H"]
                future=np.asarray(paired(theta,bank.paired_args(h,[inp[k] for k in ("U","C","V")],src)))
                libraries=[]
                for history in h[:4]:
                    args=bank.previous.prepare_inputs(np.repeat(history[None],len(targets),axis=0),probe,src)
                    p=np.asarray(run(theta,*args))[np.arange(len(targets)),12:,targets].reshape(6,21,30)
                    libraries.append((p[:,:20]-p[:,20:]).reshape(6,10,2,30))
                lib=np.stack(libraries)
                assert future.shape==(120,2,90,6) and lib.shape==(4,6,10,2,30)
                assert np.all(np.isfinite(future)) and np.all(np.isfinite(lib))
            np.savez_compressed(OUT/"predictions"/f"{model}_{seed}.npz",future=future,library=lib)
        print("Frozen forecasts for",model,flush=True)
    files=sorted((OUT/"predictions").glob("*.npz"))
    assert len(files)==len(DESIGN["seeds"])*len(MODELS)
    dump(OUT/"prediction_freeze.json",{p.name:digest(p) for p in files})


if __name__=="__main__":
    import sys
    {"train":train,"predict":predict}[sys.argv[1]]()

