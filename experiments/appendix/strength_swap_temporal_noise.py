"""Recovery with frozen measurement schedules and AR(1) observation errors."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

from mixed_memory_data import digest, dump
from select_strength_swap_times import OUT as PARENT, check_selected, read, utc
from swap_replication_design import candidates, exact_library
from swap_replication_score import verify


OUT = PARENT.parent / "strength_swap_temporal_noise"
DESIGN = read(OUT/"design.json")
PREVIOUS = read(PARENT/"design.json")
MODELS = PREVIOUS["models"]
SEEDS = PREVIOUS["seeds"]
DRAWS = PREVIOUS["test_draws"]
RHO = DESIGN["rho"]
GRIDS = [np.array(DESIGN[key]) for key in ("even_indices","selected_indices")]
SIGMA = np.sqrt(2)*DESIGN["sd_per_arm"]
FAMILY = len(MODELS)*(1+2*(len(RHO)-1))


def lock(create=False):
    assert check_selected() == GRIDS[1].tolist()
    assert PREVIOUS["reference_indices"] == GRIDS[0].tolist()
    assert PREVIOUS["sd_per_arm"] == DESIGN["sd_per_arm"] and PREVIOUS["step"] == DESIGN["step"]
    assert SEEDS == list(range(68101,68117)) and DRAWS==4096 and FAMILY==51
    parent_names = ["protocol_lock.json","schedule_freeze.json","fit_freeze.json","data_freeze.json",
                    "prediction_freeze.json","scores.json","audit.json"]
    manifest = dict(design=digest(OUT/"design.json"),scorer=digest(Path(__file__)),
                    parent={name:digest(PARENT/name) for name in parent_names})
    assert read(PARENT/"audit.json")["scores_sha256"] == manifest["parent"]["scores.json"]
    path = OUT/"protocol_lock.json"
    if path.exists():
        saved = read(path)
        assert all(saved[k]==v for k,v in manifest.items())
    else:
        assert create and not (OUT/"scores.json").exists()
        dump(path,dict(locked_utc=utc(),**manifest))
    for name,folder in [("data_freeze.json",PARENT),("fit_freeze.json",PARENT/"fits"),
                        ("prediction_freeze.json",PARENT/"predictions")]:
        verify(PARENT/name,folder)


def noise_design():
    """Matrices act on row vectors. Each schedule takes a marginal of the same path."""
    levels = []
    indices = np.arange(30)
    for rho in RHO:
        covariance = np.power(rho,np.abs(indices[:,None]-indices))
        full_chol = np.linalg.cholesky(covariance)
        schedules = []
        for ix in GRIDS:
            sub = covariance[np.ix_(ix,ix)]
            chol = np.linalg.cholesky(sub)
            whiten = np.linalg.solve(chol,np.eye(len(ix))).T
            project = np.ascontiguousarray(full_chol[ix].T)
            np.testing.assert_allclose(project.T@project,sub,atol=1e-13)
            np.testing.assert_allclose(whiten.T@sub@whiten,np.eye(len(ix)),atol=1e-13)
            schedules.append((project,whiten))
        levels.append(schedules)
    return levels


def load_network(seed):
    with np.load(PARENT/"truth"/f"{seed}.npz") as f:
        curves,parents = f["curves"],f["parents"]
    fitted = []
    for name in MODELS:
        with np.load(PARENT/"predictions"/f"{name}_{seed}.npz") as f:
            fitted.append(f["library"].astype(float)/SIGMA)
    return [exact_library(curves,j)/SIGMA for j in range(6)], parents, np.stack(fitted)


def two_record_library(lib):
    return np.ascontiguousarray(np.concatenate((lib,lib[...,::-1,:]),axis=-1).reshape(*lib.shape[:-3],20,10))


def identify(q, templates, norm, pair):
    distances = norm - 2*q@templates.T
    best = np.minimum(distances[:,::2],distances[:,1::2])
    ties = np.abs(best-best.min(axis=1,keepdims=True))<=1e-10
    return ties[:,pair]/ties.sum(axis=1)


def one_network(seed, matrices, previous):
    ground,parents,fitted = load_network(seed)
    # Axes: correlation, rule, schedule, method, paired noise draw.
    total = np.zeros((len(RHO),2,2,len(MODELS),DRAWS))
    targets = []
    for j,raw in enumerate(ground):
        pair = candidates(j)[0].index(tuple(sorted(parents[j])))
        rng = np.random.default_rng([PREVIOUS["test_noise_seed"],seed,j])
        sample = np.zeros_like(total)
        energy = np.zeros((len(RHO),2))
        # Transform the raw five-point responses once for every method and prehistory.
        cache = []
        for h,schedules in enumerate(matrices):
            entry = []
            for p,(project,white) in enumerate(schedules):
                ix = GRIDS[p]
                libs = np.take(fitted[:,:,j],ix,axis=-1)
                first = two_record_library(libs)
                second = two_record_library(libs @ white)
                signal = raw[pair][:,ix]
                energy[h,p] = np.sum((signal@white)**2)
                entry.append((signal,first,(first**2).sum(axis=-1),second,(second**2).sum(axis=-1)))
            cache.append(entry)
        for phase in range(4):
            for role in (0,1):
                innovations = rng.standard_normal((2,DRAWS,30))
                for h,schedules in enumerate(matrices):
                    for p,(project,white) in enumerate(schedules):
                        signal,lib0,norm0,lib1,norm1 = cache[h][p]
                        observed = innovations@project + signal[[role,1-role],None,:]
                        q0 = np.concatenate(tuple(observed),axis=-1)
                        q1 = np.concatenate(tuple(observed@white),axis=-1)
                        for m in range(len(MODELS)):
                            credit = identify(q0,lib0[m,phase],norm0[m,phase],pair)
                            sample[h,0,p,m] += credit/8
                            adjusted = identify(q1,lib1[m,phase],norm1[m,phase],pair) if h else credit
                            sample[h,1,p,m] += adjusted/8
        total += sample/6
        accuracy = sample.mean(axis=-1)
        assert previous["targets"][j]["target"]==j
        base = np.array(previous["targets"][j]["accuracy"])[:,:len(MODELS)]
        np.testing.assert_allclose(accuracy[0,0],base,rtol=0,atol=1e-12)
        targets.append(dict(target=j,accuracy=accuracy.tolist(),whitened_signal_energy=energy.tolist()))
    return dict(seed=seed,targets=targets,accuracy=total.mean(axis=-1).tolist()), total


def score():
    lock()
    matrices = noise_design()
    records,trials = [],[]
    for seed,old in zip(SEEDS,read(PARENT/"scores.json")["worlds"],strict=True):
        assert old["seed"]==seed
        row,a = one_network(seed,matrices,old)
        records.append(row)
        trials.append(a)
        print("Scored",seed,flush=True)
    trials = np.stack(trials)
    n = len(trials)
    gains = trials[:,:,:,1]-trials[:,:,:,0]
    network = gains.mean(axis=-1)
    mean = network.mean(axis=0)
    half = t.ppf(1-.05/(2*FAMILY),df=n-1)*network.std(axis=0,ddof=1)/np.sqrt(n)
    global_acc = trials.mean(axis=(0,-1))
    energy = np.mean([row["whitened_signal_energy"] for w in records for row in w["targets"]],axis=0)
    result = dict(lock_sha256=digest(OUT/"protocol_lock.json"),rho=RHO,rules=DESIGN["rules"],
                  schedules=DESIGN["policies"],models=MODELS,accuracy_axes=["rho","rule","schedule","model"],
                  accuracy=global_acc.tolist(),gain=mean.tolist(),simultaneous_95=np.stack((mean-half,mean+half),axis=-1).tolist(),
                  wins=(network>0).sum(axis=0).tolist(),
                  conditional_mc_se=(gains.mean(axis=0).std(axis=-1,ddof=1)/np.sqrt(DRAWS)).tolist(),
                  whitened_signal_energy=energy.tolist(),worlds=records)
    dump(OUT/"scores.json",result)
    print("Gains in percentage points, Euclidean then covariance-aware")
    for k,x in enumerate(RHO):
        print(x,np.round(100*mean[k],2).tolist())


if __name__=="__main__":
    if sys.argv[1:]==["lock"]:
        lock(create=True)
    elif sys.argv[1:]==["score"]:
        score()
    else:
        raise SystemExit("Use lock or score")
