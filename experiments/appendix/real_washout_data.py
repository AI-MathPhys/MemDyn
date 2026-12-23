"""Raw source-column reader and information boundaries for the Sen pulse benchmark."""
import csv
import json
from pathlib import Path

import numpy as np

from mixed_memory_data import digest,dump
from neural_rate_pulse_data import now
from nfkb_activity_ode import selected_matrix

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/stage3/neural_rate_nfkb_washout"
RAW=ROOT/"data/raw/activity_shapes/sen"
D=json.loads((OUT/"design.json").read_text())
LIG=D["ligands"]
GTYPE=D["genotypes"]
TIME=np.asarray(D["times_h"])
RNA=RAW/"data/mRNA.nfkbgene.rpkm.csv"
EMSA=[RAW/f"data/Final_EMSA_{g}.csv" for g in ("ifnar","ifnarikba")]
MAPPING={"IL1":"","TNF":".t","LPS":".l"}


def read(path):
    return json.loads(path.read_text())


def lock(create=False):
    archived={r["path"].replace(chr(92),"/"):r["sha256"] for r in read(RAW/"downloads.json")}
    inputs={p.relative_to(ROOT).as_posix():digest(p) for p in [RNA,*EMSA,RAW/"auxilary_functions.R"]}
    assert all(v==archived[k] for k,v in inputs.items())
    scripts=["real_washout_data.py","fit_real_washout.py","score_real_washout.py","nfkb_activity_ode.py"]
    spec=dict(inputs=inputs,design=digest(OUT/"design.json"),
              scripts={name:digest(Path(__file__).with_name(name)) for name in scripts})
    path=OUT/"lock.json"
    if path.exists():
        assert read(path)["spec"]==spec
    else:
        assert create and not (OUT/"fits").exists()
        dump(path,dict(utc=now(),spec=spec))


def columns(ligands):
    return [f"X{t:g}.{g}{MAPPING[l]}.{r}" for l in ligands for g in GTYPE
            for r in D["replicates"] for t in TIME]


def responses(ligands):
    # Only requested RNA columns are converted to numeric values.
    genes,raw=selected_matrix(RNA,columns(ligands))
    data=raw.T.reshape(len(ligands),2,2,len(TIME),len(genes))
    assert len(genes)==177 and np.isfinite(data).all() and (data>=0).all()
    log=np.log2(1+data)
    return genes,log-log[:,:,:,0:1,:]


def activity(ligands):
    tables=[]
    for p in EMSA:
        with p.open(newline="") as f:
            rows=list(csv.DictReader(f))
        ts=np.array([float(line.get("Time",line.get("time")))/60 for line in rows])
        np.testing.assert_array_equal(ts,[0,.5,1,1.5,2,4,6,8])
        tables.append(np.array([[float(line[l]) for line in rows] for l in ligands]))
    raw=np.stack(tables,axis=1)
    return ts,np.maximum(raw-raw[:,:,:1],0)


def input_grid(ligands,fit_ligands,dt=.1):
    _,train=activity(fit_ligands)
    ts,values=activity(ligands)
    scale=float(train.max())
    grid=np.arange(round(8/dt))*dt
    result=[]
    for v in values.reshape(-1,len(ts)):
        result.append(np.stack([np.interp(grid+t,ts,v)/scale for t in (0,dt/2)],axis=-1))
    return np.array(result,dtype=np.float32),scale


def source_ligands(held):
    return [l for l in LIG if l!=held]


def fold_seal(held):
    lock()
    out=OUT/held
    signatures={}
    allowed=source_ligands(held)
    for model in D["models"]:
        meta=read(out/f"{model}.json")
        assert meta["source_ligands"]==allowed and meta["rna_columns"]==columns(allowed)
        assert meta["predictions"]==digest(out/f"{model}.npz") and meta["protocol"]==digest(OUT/"lock.json")
        signatures[model]=digest(out/f"{model}.json")
    dest=out/"freeze.json"
    if dest.exists():
        assert read(dest)["models"]==signatures
    else:
        assert not (out/"test_opened.json").exists()
        dump(dest,dict(utc=now(),models=signatures,held=held))
    return digest(dest)


if __name__=="__main__":
    import sys
    if sys.argv[1]=="lock":
        lock(True)
    else:
        fold_seal(sys.argv[1])
