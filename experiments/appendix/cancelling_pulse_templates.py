"""Construct frozen intervention libraries before generating query noise."""
from itertools import combinations,permutations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm

from mixed_memory_data import digest,dump
import two_parent_data as prior
from multiscale_gw_data import periodic_orbit

OUT=prior.OUT.parent/"cancelling_fast_pulses"
D=json.loads((OUT/"design.json").read_text())
SIGMA=np.sqrt(2)*.015
MODELS=D["models"]
SETTINGS=[(d,r) for d in D["spacing"] for r in D["ratio"]]


def check_frozen():
    for file,folder in (("fit_inputs.json",prior.OUT),("fit_freeze.json",prior.OUT/"fits"),
                        ("data_freeze.json",prior.OUT),("prediction_freeze.json",prior.OUT/"predictions")):
        for name,expected in json.loads((prior.OUT/file).read_text()).items():
            assert digest(folder/name)==expected,(file,name)


def candidates(target):
    possible=[i for i in range(6) if i!=target]
    pairs=list(combinations(possible,2))
    return pairs,[order for pair in pairs for order in permutations(pair)]


def amplitudes(ratio):
    first=.2*np.sqrt(2/(1+ratio**2))
    return first,ratio*first


def make_schedule(target,spacing,ratio):
    _,order=candidates(target)
    start=round(10*spacing)
    release=start+24
    u=np.zeros((21,release+60,6))
    c=np.ones_like(u,dtype=bool)
    c[:,release:,target]=False
    v=np.zeros_like(u)
    a,b=amplitudes(ratio)
    for k,(i,j) in enumerate(order):
        v[k,:24,i]=a
        v[k,start:release,j]=b
    return (u,c,v),release//2


def oracle(case,spacing,ratio):
    seed,j=case["seed"],case["target"]
    w=prior.network(seed)
    assert set(w["parents"][j])==set(case["parents"]) and np.all(w["kinds"][j]==0)
    assert np.prod(w["weight"][j])<0
    # For fast edges only the first, fast, 3-stage branch is active.
    components=np.zeros((6,2,30))
    for s,i in enumerate(w["parents"][j]):
        rate=w["fast"][j,s]
        F=rate*(np.diag([-1.]*3)+np.diag([1.]*2,-1))
        A=np.zeros((4,4));A[:3,:3]=F;A[3,2]=w["weight"][j,s];A[3,3]=-w["decay"][j]
        step=expm(.2*A)
        for role,(amp,gap) in enumerate(zip(amplitudes(ratio),(spacing,0.))):
            h=expm(gap*F)@(np.eye(3)-expm(2.4*F))@np.full(3,np.tanh(amp))
            state=np.r_[h,0.]
            for t in range(30):
                state=step@state
                components[i,role,t]=state[-1]
    _,order=candidates(j)
    return np.array([components[i,0]+components[k,1] for i,k in order]).reshape(10,2,30),components


def generate():
    import multiscale_gw_fit as bank
    check_frozen()
    (OUT/"templates").mkdir(exist_ok=True)
    for model in MODELS:
        _,_,run=bank.compiled(model)
        for case in D["cases"]:
            seed,target=case["seed"],case["target"]
            with np.load(prior.OUT/"fits"/f"{model}_{seed}.npz") as fit:
                theta=fit["theta"]
            with np.load(prior.OUT/"inputs"/f"{seed}.npz") as inp,np.load(prior.OUT/"source"/f"{seed}.npz") as src:
                hist=np.repeat(inp["H"][:4],21,axis=0)
                out=[]
                for d,r in SETTINGS:
                    sched,release=make_schedule(target,d,r)
                    acts=tuple(np.tile(a,(4,1,1)) for a in sched)
                    p=bank.previous.prepare_inputs(hist,acts,src)
                    pred=np.asarray(run(theta,*p))[:,release:,target].reshape(4,21,30)
                    out.append((pred[:,:20]-pred[:,20:]).reshape(4,10,2,30))
            templates=np.stack(out)
            assert np.isfinite(templates).all()
            _,oldrecords=prior.probe_library()
            pairs,_=candidates(target)
            with np.load(prior.OUT/"predictions"/f"{model}_{seed}.npz") as f:
                original=f["probes"]
            expected=np.stack([original[:,oldrecords.index((target,"sync",i,j))]-original[:,oldrecords.index((target,"sync",-1,-1))] for i,j in pairs],axis=1)
            np.testing.assert_allclose(expected,templates[SETTINGS.index((0,1))][:,:,0],atol=1e-12,rtol=0)
            np.savez_compressed(OUT/"templates"/f"{model}_{seed}.npz",library=templates)
            print("Frozen templates",model,seed,flush=True)
    files=[*sorted((OUT/"templates").glob("*.npz")),OUT/"design.json"]
    dump(OUT/"template_freeze.json",{p.relative_to(OUT).as_posix():digest(p) for p in files})


def nominate():
    for name,h in json.loads((OUT/"template_freeze.json").read_text()).items():
        assert digest(OUT/name)==h
    margins=[]
    for case in D["cases"]:
        pairs,_=candidates(case["target"]); truth=pairs.index(tuple(case["parents"]))
        with np.load(OUT/"templates"/f"learned_gw_{case['seed']}.npz") as f:
            stack=f["library"]
        true=stack[:,:,truth]
        rivals=np.delete(stack,truth,axis=2).reshape(len(SETTINGS),4,18,30)
        distances=np.linalg.norm(true[:,:,:,None,:]-rivals[:,:,None,:,:],axis=-1)/SIGMA
        margins.append(distances.min(axis=-1).mean(axis=(1,2)))
    proxy=np.mean(margins,axis=0)
    idx=int(np.argmax(proxy))
    dump(OUT/"nomination.json",dict(index=idx,setting=SETTINGS[idx],min_distance_proxy=proxy.tolist(),
                                    template_manifest=digest(OUT/"template_freeze.json")))
    print("Template-only design choice",SETTINGS[idx],flush=True)


def verify_oracles():
    checks=[]
    for case in D["cases"]:
        seed,target=case["seed"],case["target"]
        w=prior.network(seed);Z=periodic_orbit()(np.array([.125]))
        worst=0.
        for spacing,ratio in ((0,1),(.8,2),(2.4,.25),(3.2,4)):
            schedule,release=make_schedule(target,spacing,ratio)
            _,direct=prior.simulate(w,schedule,np.repeat(Z,21,axis=0))
            expected,_=oracle(case,spacing,ratio)
            diff=(direct[:20,release:,target]-direct[-1,release:,target]).reshape(10,2,30)
            worst=max(worst,float(np.max(abs(expected-diff))))
        assert worst<2e-7
        checks.append(dict(seed=seed,max_error=worst))
    dump(OUT/"oracle_audit.json",checks)


if __name__=="__main__":
    if sys.argv[1]=="predict":
        generate()
        nominate()
    else:
        verify_oracles()

