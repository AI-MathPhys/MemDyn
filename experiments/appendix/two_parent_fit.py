"""Refit the prior three architectures with identical training and validation rules."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from mixed_memory_data import digest, dump
import multiscale_gw_fit as bank
from two_parent_data import OUT, DESIGN, probe_library


def hashes():
    files=[Path(__file__),Path(__file__).with_name("two_parent_data.py"),Path(bank.__file__),
           Path(bank.previous.__file__),Path(bank.core.__file__),bank.core.TWIN/"src/nonmarkov/phase_type.py",
           OUT/"design.json",OUT/"data_freeze.json"]
    return {str(p):digest(p) for p in files}


def train():
    lock=OUT/"fit_inputs.json"
    if lock.exists():
        assert json.loads(lock.read_text())==hashes()
    else:
        dump(lock,hashes())
    # The previous study's fit function uses a module-level results directory.
    # Scope it to this run without changing its frozen source or any prior fits.
    with patch.object(bank,"OUT",OUT):
        for model in DESIGN["models"]:
            chunk,paired,_=bank.compiled(model)
            for seed in DESIGN["seeds"]:
                if not (OUT/"fits"/f"{model}_{seed}.json").exists():
                    bank.fit(model,seed,chunk,paired)
    dump(OUT/"fit_freeze.json",{p.name:digest(p) for p in sorted((OUT/"fits").iterdir())})


def predict():
    assert json.loads((OUT/"fit_inputs.json").read_text())==hashes()
    for name,sha in json.loads((OUT/"fit_freeze.json").read_text()).items():
        assert digest(OUT/"fits"/name)==sha
    actions,records=probe_library()
    targets=np.array([r[0] for r in records])
    for model in DESIGN["models"]:
        _,paired,run=bank.compiled(model)
        for seed in DESIGN["seeds"]:
            with np.load(OUT/"fits"/f"{model}_{seed}.npz") as fit:
                theta=fit["theta"]
            with np.load(OUT/"source"/f"{seed}.npz") as src,np.load(OUT/"inputs"/f"{seed}.npz") as inputs:
                h=inputs["H"]
                future=np.asarray(paired(theta,bank.paired_args(h,[inputs[k] for k in ("U","C","V")],src)))
                probes=[]
                for history in h[:4]:
                    p=bank.previous.prepare_inputs(np.repeat(history[None],len(records),axis=0),actions,src)
                    raw=np.asarray(run(theta,*p))
                    probes.append(raw[np.arange(len(records)),12:,targets])
            assert np.isfinite(future).all() and np.isfinite(probes).all()
            np.savez_compressed(OUT/"predictions"/f"{model}_{seed}.npz",future=future,probes=probes)
        print("Predicted",model,flush=True)
    dump(OUT/"prediction_freeze.json",{p.name:digest(p) for p in sorted((OUT/"predictions").iterdir())})


if __name__=="__main__":
    {"train":train,"predict":predict}[sys.argv[1]]()

