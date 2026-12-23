"""Learn one sampling policy on design networks and freeze it before new graphs exist."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

import select_strength_swap_times as previous
from mixed_memory_data import digest, dump
from select_strength_swap_times import read, utc


OUT = previous.OUT.parent / "correlated_time_selection"
D = read(OUT/"design.json")
MODELS = D["models"]
TRAIN = previous.TRAIN


def lock(create=False):
    assert previous.check_selected() == D["iid"]
    assert D["design_seeds"] == previous.DESIGN["design_seeds"]
    assert D["even"]==previous.DESIGN["reference_indices"] and MODELS==previous.MODELS
    assert D["sd_per_arm"]==previous.DESIGN["sd_per_arm"]
    assert set(D["seeds"]).isdisjoint(previous.DESIGN["seeds"]+D["design_seeds"])
    assert len(set(D["seeds"]))==16
    state = dict(design=digest(OUT/"design.json"),prior_schedule=digest(previous.OUT/"schedule_freeze.json"),
                 training_data=digest(TRAIN/"data_freeze.json"),training_libraries=digest(TRAIN/"prediction_freeze.json"),
                 code={n:digest(Path(__file__).with_name(n)) for n in
                       ["select_correlated_times.py","select_strength_swap_times.py","fit_strength_swap_time_networks.py","swap_replication_fit.py","strength_swap_temporal_noise.py"]})
    path = OUT/"protocol_lock.json"
    if path.exists():
        saved = read(path)
        assert all(saved[k]==v for k,v in state.items())
    else:
        assert create and not (OUT/"source").exists()
        dump(path,dict(locked_utc=utc(),**state))


def check_selected():
    lock()
    s = read(OUT/"selected_times.json")
    assert read(OUT/"schedule_freeze.json")["selection_sha256"]==digest(OUT/"selected_times.json")
    assert s["lock"]==digest(OUT/"protocol_lock.json")
    ix = s["indices"]
    assert ix==sorted(set(ix)) and len(ix)==5 and ix[0]>=0 and ix[-1]<30
    return ix


def covariance(rho):
    k = np.arange(30)
    return rho**np.abs(k[:,None]-k)


def transforms(rho,selected,choices):
    # Output columns whiten the existing observations and standardize each
    # prospective observation conditional on the entire existing schedule.
    cov = covariance(rho)
    eye = np.eye(30)
    base = eye[:,selected]
    residual = eye[:,choices].copy()
    if selected:
        sub = cov[np.ix_(selected,selected)]
        coeff = np.linalg.solve(sub,cov[np.ix_(selected,choices)])
        residual[selected,:] -= coeff
        base = base @ np.linalg.solve(np.linalg.cholesky(sub),np.eye(len(selected))).T
    variance = (residual*(cov@residual)).sum(axis=0)
    return np.column_stack((base,residual/np.sqrt(variance)))


def nominees(targets,selected,choices):
    draws = D["selection_draws"]
    levels = D["training_rho"]
    totals = np.zeros((len(choices),len(levels),len(MODELS)))
    basis = [transforms(r,selected,choices) for r in levels]
    noise_basis = [np.linalg.cholesky(covariance(r)).T@b for r,b in zip(levels,basis)]
    size = len(selected)
    for seed,j,pair,ground,libs in targets:
        rng = np.random.default_rng([D["selection_noise_seed"],seed,j])
        cache = []
        for b in basis:
            first = (libs@b).reshape(3,4,20,-1)
            second = (libs[:,:,:,::-1,:]@b).reshape(3,4,20,-1)
            cache.append((first,second,ground[pair]@b))
        for phase in range(4):
            for role in (0,1):
                z = rng.standard_normal((2,draws,30))
                for h,(first,second,signal) in enumerate(cache):
                    q1,q2 = z@noise_basis[h] + signal[[role,1-role],None,:]
                    for m in range(len(MODELS)):
                        u,v = first[m,phase],second[m,phase]
                        bias = (u*u+v*v)
                        base = bias[:,:size].sum(axis=1) - 2*(q1[:,:size]@u[:,:size].T+q2[:,:size]@v[:,:size].T)
                        # One block per candidate time, one row per noise draw.
                        loss = base[None,:,:]+bias[:,size:].T[:,None,:]-2*(
                            q1[:,size:].T[:,:,None]*u[:,size:].T[:,None,:] +
                            q2[:,size:].T[:,:,None]*v[:,size:].T[:,None,:])
                        best = np.minimum(loss[:,:,::2],loss[:,:,1::2])
                        tied = np.abs(best-best.min(axis=2,keepdims=True))<=1e-10
                        totals[:,h,m] += (tied[:,:,pair]/tied.sum(axis=2)).sum(axis=1)
    return totals / (len(targets)*8*draws)


def select():
    lock(True)
    if (OUT/"schedule_freeze.json").exists():
        check_selected()
        return
    assert not (OUT/"source").exists()
    targets = previous.load_design_targets()
    selected,steps = [],[]
    for _ in range(5):
        choices = [i for i in range(30) if i not in selected]
        scores = nominees(targets,selected,choices)
        averaged = scores.mean(axis=(1,2))
        win = int(np.flatnonzero(averaged>=averaged.max()-1e-12)[0])
        selected.append(choices[win])
        steps.append(dict(index=choices[win],choices=choices,accuracy=scores.tolist()))
        print("Training schedule",selected,averaged[win],flush=True)
    ix = sorted(selected)
    dump(OUT/"selected_times.json",dict(indices=ix,times=[round(.2*(k+1),1) for k in ix],
             lock=digest(OUT/"protocol_lock.json"),steps=steps,accuracy=scores[win].tolist()))
    dump(OUT/"schedule_freeze.json",dict(frozen_utc=utc(),selection_sha256=digest(OUT/"selected_times.json")))
    check_selected()


def fresh(stages):
    import fit_strength_swap_time_networks as runner
    with patch.multiple(runner,OUT=OUT,DESIGN=D,check_selected=check_selected):
        for stage in stages:
            runner.run(stage)


if __name__=="__main__":
    if sys.argv[1:]==["select"]:
        select()
    elif sys.argv[1:]:
        fresh(sys.argv[1:])
