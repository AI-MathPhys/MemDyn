"""Controlled paired-pulse simulator and locked split construction."""
from datetime import datetime, timezone
from itertools import permutations,product
from pathlib import Path
import json

import numpy as np

from mixed_memory_data import digest,dump
from two_parent_data import network

OUT=Path(__file__).resolve().parents[1]/"results/stage3/neural_rate_pulse"
PRIOR=OUT.parent/"paired_time_certificate"
D=json.loads((OUT/"design.json").read_text())
STEPS=48
ORDERS=list(permutations(range(6),2))


def now():
    return datetime.now(timezone.utc).isoformat()


def read(name):
    return json.loads((OUT/name).read_text())


def lock(create=False):
    protocol=json.loads((PRIOR/"primary_identity.json").read_text())
    assert protocol["control_data"]==digest(PRIOR/"controls.npz")
    assert protocol["schedule"]==digest(PRIOR/"schedule_freeze.json")
    assert json.loads((PRIOR/"schedule_freeze.json").read_text())["selection_sha256"]==digest(PRIOR/"selected_times.json")
    spec=dict(design=digest(OUT/"design.json"),controls=protocol["control_data"],
              schedule=digest(PRIOR/"selected_times.json"),sources={
                  name:digest(Path(__file__).with_name(name)) for name in
                  ["neural_rate_pulse_data.py","neural_rate_pulse_fit.py","neural_rate_pulse_score.py","multiscale_gw_fit.py","two_parent_data.py"]})
    if (OUT/"lock.json").exists():
        assert read("lock.json")["spec"]==spec
    else:
        assert create and not (OUT/"fits").exists()
        dump(OUT/"lock.json",dict(utc=now(),spec=spec))
    return spec


def cases(split):
    spec=D[split]
    ratios=[spec["ratio"]] if split=="test" else spec["ratios"]
    return np.array([(round(d/.2),amplitude,ratio,i,k)
                     for d,amplitude,ratio,(i,k) in product(spec["durations"],spec["strong"],ratios,ORDERS)])


def pulses(rows):
    duration,amp,ratio,i,k=rows.T
    source=np.zeros((len(rows),6))
    source[np.arange(len(rows)),i.astype(int)]=amp/ratio
    source[np.arange(len(rows)),k.astype(int)]=amp
    return (np.arange(STEPS)[None,:,None]<duration[:,None,None])*source[:,None,:]


def world(seed):
    original=network(seed)
    rng=np.random.default_rng([seed,813])
    rates=rng.uniform([.55,1.35,3.0],[.85,1.85,4.0],(6,3))
    mix=np.zeros((6,3,6))
    direct=np.zeros((6,6))
    for j,(parents,types,gain) in enumerate(zip(original["parents"],original["kinds"],original["weight"])):
        for source,kind,w in zip(parents,types,gain):
            if kind==0:
                mix[source,2,j]=w
            elif kind==1:
                mix[source,0,j]=w
            else:
                mix[source,2,j]=w
                mix[source,0,j]=-1.25*w
            direct[source,j]=rng.uniform(.05,.12)*w
    return dict(parents=original["parents"],rate=rates,mix=mix.reshape(18,6),direct=direct,
                decay=original["decay"],kon=rng.uniform(1.5,3.,6),koff=rng.uniform(.4,.9,6),
                boost=rng.uniform(2.0,3.5,6))


def simulate(w,regime,rows,dt=.025):
    """Independent concentration equations: integrate the two applied sources in the same solve."""
    raw=pulses(rows)
    params={k:v for k,v in w.items() if k!="parents"}
    s=np.zeros((len(rows),48))  # two banks of 18, six occupancies, six targets
    out=[]
    def field(y,a):
        z=y[:,:18].reshape(-1,6,3)
        h=y[:,18:36].reshape(-1,6,3)
        b=y[:,36:42]
        rate=params["rate"]
        if regime=="asymmetric":
            rate=rate*(.42+params["boost"]*b+.65*a)[:,:,None]
        dz=rate*(a[:,:,None]-z)
        dh=rate*(z-h)
        db=params["kon"]*a*(1-b)-params["koff"]*b
        dy=-params["decay"]*y[:,42:]+a@params["direct"]+y[:,18:36]@params["mix"]
        return np.column_stack([dz.reshape(len(y),18),dh.reshape(len(y),18),db,dy])
    for k in range(STEPS):
        a=np.tanh(raw[:,k])
        for _ in range(round(.2/dt)):
            v1=field(s,a)
            v2=field(s+dt/2*v1,a)
            v3=field(s+dt/2*v2,a)
            v4=field(s+dt*v3,a)
            s+=dt/6*(v1+2*v2+2*v3+v4)
        out.append(s[:,42:].copy())
    return np.stack(out,axis=1)


def training_data():
    lock(True)
    folder=OUT/"training"
    folder.mkdir(exist_ok=True)
    if (OUT/"training_freeze.json").exists():
        assert all(digest(folder/k)==v for k,v in read("training_freeze.json").items())
        return
    for seed in D["seeds"]:
        w=world(seed)
        for regime in D["regimes"]:
            path=folder/f"{seed}_{regime}.npz"
            arrays={}
            for split in ("train","validation"):
                spec=D[split]
                rows=cases(split)
                means=simulate(w,regime,rows)
                rng=np.random.default_rng([seed,107 if split=="train" else 109])
                rows=np.repeat(rows,spec["replicates"],axis=0)
                means=np.repeat(means,spec["replicates"],axis=0)
                arms=rng.normal(0,spec["sd_per_arm"],(2,*means.shape))
                y=means+arms[0]-arms[1]
                arrays[split+"_y"]=y.astype("float32")
                arrays[split+"_rows"]=rows
                if split=="train":
                    valid=np.arange(STEPS)<rows[:,0,None]+30
                    arrays["scale"]=np.maximum(np.sqrt((y[valid]**2).mean(axis=0)),.03)
            np.savez_compressed(path,**arrays)
        print("Training data",seed,flush=True)
    dump(OUT/"training_freeze.json",{p.name:digest(p) for p in sorted(folder.glob("*.npz"))})


if __name__=="__main__":
    training_data()
