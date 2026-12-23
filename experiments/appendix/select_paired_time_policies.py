"""Fit control-only covariance and compare nested five-time selectors on design networks."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

import select_correlated_times as old
from mixed_memory_data import digest,dump
from select_strength_swap_times import read, utc


OUT = old.OUT.parent/"paired_time_certificate"
D = read(OUT/"design.json")
MODELS = D["models"]
LEVELS = D["rho"]
SIGMA = np.sqrt(2)*D["sd_per_arm"]


def lock(create=False):
    assert old.check_selected() and set(D["seeds"]).isdisjoint(D["design_seeds"]+old.D["seeds"]+old.previous.DESIGN["seeds"])
    assert old.D["design_seeds"]==D["design_seeds"] and len(set(D["seeds"]))==16
    content = dict(design=digest(OUT/"design.json"), prior=digest(old.OUT/"protocol_lock.json"),
                   source={p:digest(Path(__file__).with_name(p)) for p in
                           ["select_paired_time_policies.py","select_correlated_times.py","select_strength_swap_times.py",
                            "fit_strength_swap_time_networks.py","swap_replication_fit.py"]})
    path=OUT/"protocol_lock.json"
    if path.exists():
        recorded=read(path)
        assert all(recorded[k]==v for k,v in content.items())
    else:
        assert create and not (OUT/"source").exists()
        dump(path,dict(locked_utc=utc(),**content))


def generate_controls():
    spec=D["controls"]
    data=[]
    for h,rho in enumerate(LEVELS):
        rng=np.random.default_rng([spec["seed"],h])
        L=np.linalg.cholesky(old.covariance(rho))
        arms=(rng.normal(size=(2,spec["pairs_per_regime"],30))@L.T)*D["sd_per_arm"]
        data.append(arms)
    np.savez_compressed(OUT/"controls.npz",null_arms=np.stack(data))


def fit_control_parameters(arms):
    # Only the control observations enter this estimator. Time-specific means allow
    # a nonzero common background. Contrast variance includes both arms.
    contrast=arms[0]-arms[1]
    residual=contrast-contrast.mean(axis=0)
    cov=residual.T@residual/(len(residual)-1)
    diagonal=cov.diagonal()
    rho=2*np.diag(cov,1).sum()/(diagonal[:-1]+diagonal[1:]).sum()
    return dict(rho=float(np.clip(rho,0,.995)),contrast_sd=float(np.sqrt(diagonal.mean())))


def fitted_controls():
    with np.load(OUT/"controls.npz") as f:
        return [fit_control_parameters(arms) for arms in f["null_arms"]]


def check_selected():
    lock()
    policies=read(OUT/"selected_times.json")
    freeze=read(OUT/"schedule_freeze.json")
    assert freeze["selection_sha256"]==digest(OUT/"selected_times.json")
    assert policies["controls_sha256"]==digest(OUT/"controls.npz") and policies["protocol"]==digest(OUT/"protocol_lock.json")
    for key in ["free","progression"]:
        grid=policies[key]
        assert len(grid)==5 and grid==sorted(set(grid)) and 0<=grid[0]<=grid[-1]<30
    return policies["free"]


def all_progressions(targets,params):
    grids=[tuple(s+d*k for k in range(5)) for d in range(1,8) for s in range(30-4*d)]
    scores=np.zeros((len(grids),len(LEVELS),len(MODELS)))
    draws=D["selection_draws"]
    chols=[np.linalg.cholesky(old.covariance(r)) for r in LEVELS]
    for seed,j,pair,ground,libs in targets:
        rng=np.random.default_rng([D["selection_noise_seed"],seed,j])
        for phase in range(4):
            for role in range(2):
                z=rng.standard_normal((2,draws,30))
                for h,par in enumerate(params):
                    unit=SIGMA/par["contrast_sd"]
                    observed=(z@chols[h].T + ground[pair,[role,1-role],None,:])*unit
                    for m in range(3):
                        lib=libs[m,phase]*unit
                        u=lib.reshape(20,30).T
                        v=lib[:,::-1].reshape(20,30).T
                        def cost(a,b,p,q):
                            return (a*a+b*b)[:,None,:]-2*(p.T[:,:,None]*a[:,None,:]+q.T[:,:,None]*b[:,None,:])
                        first=cost(u,v,*observed)
                        pos=0
                        for d in range(1,8):
                            coeff=par["rho"]**d
                            inv=1/(1-coeff**2)
                            innov=cost(u[d:]-coeff*u[:-d],v[d:]-coeff*v[:-d],
                                       *(observed[:,:,d:]-coeff*observed[:,:,:-d]))*inv
                            count=30-4*d
                            joint=first[:count].copy()
                            for k in range(4):
                                joint+=innov[k*d:k*d+count]
                            best=np.minimum(joint[:,:,::2],joint[:,:,1::2])
                            ties=np.abs(best-best.min(axis=2,keepdims=True))<=1e-10
                            scores[pos:pos+count,h,m]+=(ties[:,:,pair]/ties.sum(axis=2)).sum(axis=1)
                            pos+=count
    assert len(grids)==98
    return grids,scores/(len(targets)*8*draws)


def select():
    lock(True)
    if (OUT/"schedule_freeze.json").exists():
        check_selected()
        return
    assert not (OUT/"source").exists()
    generate_controls()
    params=fitted_controls()
    targets=old.previous.load_design_targets()
    print("Control fits",params,flush=True)
    grids,scores=all_progressions(targets,params)
    avg=scores.mean(axis=(1,2))
    best=min((i for i,x in enumerate(avg) if x>=max(avg)-1e-12),key=lambda i:grids[i])
    ap=list(grids[best])
    print("Best progression",ap,avg[best],flush=True)
    original=old.transforms
    def control_transform(level,selected,choices):
        par=params[LEVELS.index(level)]
        return original(par["rho"],selected,choices)*(SIGMA/par["contrast_sd"])
    old_spec=dict(training_rho=LEVELS,selection_draws=D["selection_draws"],selection_noise_seed=D["selection_noise_seed"])
    history=[]
    with patch.multiple(old,transforms=control_transform,D=old_spec):
        greedy=[]
        for _ in range(5):
            choices=[i for i in range(30) if i not in greedy]
            a=old.nominees(targets,greedy,choices)
            av=a.mean(axis=(1,2))
            i=int(np.flatnonzero(av>=av.max()-1e-12)[0])
            greedy.append(choices[i])
            history.append(dict(chosen=choices[i],scores=av.tolist(),choices=choices))
        start=sorted(greedy) if av[i]>avg[best]+1e-12 else ap
        free=start
        win_score=float(max(av[i],avg[best]))
        local=[]
        for removed in start:
            base=[i for i in start if i!=removed]
            choices=[i for i in range(30) if i not in start]
            a=old.nominees(targets,base,choices)
            for j,time in enumerate(choices):
                grid=sorted(base+[time])
                score=float(a[j].mean())
                local.append(dict(indices=grid,score=score))
        highest=max(x["score"] for x in local)
        if highest>win_score+1e-12:
            free=min(x["indices"] for x in local if x["score"]>=highest-1e-12)
            win_score=next(x["score"] for x in local if x["indices"]==free)
    result=dict(free=free,progression=ap,greedy=sorted(greedy),refinement_start=start,
        free_accuracy=win_score,progression_accuracy=float(avg[best]),control_parameters=params,
        progressions=[dict(indices=g,accuracy=s.tolist()) for g,s in zip(grids,scores)],greedy_path=history,one_swap=local,
        protocol=digest(OUT/"protocol_lock.json"),controls_sha256=digest(OUT/"controls.npz"))
    dump(OUT/"selected_times.json",result)
    dump(OUT/"schedule_freeze.json",dict(frozen_utc=utc(),selection_sha256=digest(OUT/"selected_times.json")))
    print("Locked",free,ap,win_score,avg[best],flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["select"]:
        select()
    else:
        import fit_strength_swap_time_networks as runner
        with patch.multiple(runner,OUT=OUT,DESIGN=D,check_selected=check_selected):
            for stage in sys.argv[1:]:
                runner.run(stage)
