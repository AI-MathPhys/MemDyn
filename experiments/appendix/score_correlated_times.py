"""Compare three frozen schedules on newly fitted networks under identical observation paths."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import t

import strength_swap_temporal_noise as prior
from mixed_memory_data import digest, dump
from select_correlated_times import D, OUT, TRAIN, MODELS, check_selected, covariance, read
from swap_replication_score import verify


def setup(schedules, levels):
    settings = []
    for ir,rho in enumerate(levels):
        cov = covariance(rho)
        chol = np.linalg.cholesky(cov)
        for p,ix in enumerate(schedules):
            sub = cov[np.ix_(ix,ix)]
            white = np.linalg.solve(np.linalg.cholesky(sub),np.eye(5)).T
            proj = np.ascontiguousarray(chol[ix].T)
            np.testing.assert_allclose(proj.T@proj,sub,atol=1e-13)
            settings.append((ir,p,ix,proj,white))
    return settings


def recursive_path(z,rho):
    path = z.copy()
    for t_idx in range(1,path.shape[-1]):
        path[...,t_idx] = rho*path[...,t_idx-1]+np.sqrt(1-rho**2)*z[...,t_idx]
    return path


def score_one(folder,seed,levels,schedules,draws,noise_seed,audit=False):
    with patch.object(prior,"PARENT",folder):
        truth,parents,models = prior.load_network(seed)
    transforms = setup(schedules,levels)
    totals = np.zeros((len(levels),2,len(schedules),3,draws))
    targets = []
    checked = 0
    for j,raw in enumerate(truth):
        pair = prior.candidates(j)[0].index(tuple(sorted(parents[j])))
        rng = np.random.default_rng([noise_seed,seed,j])
        contributions = np.zeros_like(totals)
        cache = []
        for h,p,ix,project,white in transforms:
            lib = np.take(models[:,:,j],ix,axis=-1)
            signal = raw[pair][:,ix]
            bank = [prior.two_record_library(lib),prior.two_record_library(lib@white)]
            cache.append((bank,[(b*b).sum(axis=-1) for b in bank],signal))
        for phase in range(4):
            for role in (0,1):
                z = rng.standard_normal((2,draws,30))
                do_check = audit and j==seed%6 and phase==seed%4
                for (h,p,ix,project,white),(bank,norms,signal) in zip(transforms,cache):
                    observed = z@project + signal[[role,1-role],None,:]
                    base_q = np.concatenate(tuple(observed),axis=-1)
                    white_q = np.concatenate(tuple(observed@white),axis=-1)
                    if do_check:
                        rec = np.take(recursive_path(z[:,:16],levels[h]),ix,axis=-1)+signal[[role,1-role],None,:]
                        direct_q = np.concatenate(tuple(rec),axis=-1)
                        np.testing.assert_allclose(direct_q,base_q[:16],atol=2e-13)
                    for rule,q in enumerate([base_q,white_q]):
                        if do_check:
                            c = covariance(levels[h])[np.ix_(ix,ix)] if rule else np.eye(5)
                            block = np.kron(np.eye(2),c)
                        for m in range(3):
                            lib = bank[rule][m,phase]
                            credit = prior.identify(q,lib,norms[rule][m,phase],pair)
                            contributions[h,rule,p,m] += credit/8
                            if do_check:
                                traces = np.take(models[m,phase,j],ix,axis=-1)
                                explicit = np.concatenate((traces,traces[:,::-1]),axis=-1)
                                error = (direct_q[:,None,None,:]-explicit[None]).reshape(-1,10)
                                loss = (np.linalg.solve(block,error.T).T*error).sum(axis=1).reshape(len(direct_q),10,2)
                                best = loss.min(axis=2)
                                ties = np.abs(best-best.min(axis=1,keepdims=True))<=1e-10
                                np.testing.assert_array_equal(credit[:len(direct_q)],ties[:,pair]/ties.sum(axis=1))
                                checked += len(direct_q)
        totals += contributions/6
        targets.append(dict(target=j,accuracy=contributions.mean(axis=-1).tolist()))
    return dict(seed=seed,targets=targets,accuracy=totals.mean(axis=-1).tolist()),totals,checked


def main():
    chosen = check_selected()
    schedules = [np.asarray(a) for a in [D["even"],D["iid"],chosen]]
    meta = read(OUT/"generation_start.json")
    assert meta["schedule_sha256"]==digest(OUT/"schedule_freeze.json")
    assert read(OUT/"schedule_freeze.json")["frozen_utc"]<=meta["started_utc"]
    assert read(OUT/"experiment_inputs.json")["schedule"]==meta["schedule_sha256"]
    for manifest,folder in [("data_freeze.json",OUT),("fit_freeze.json",OUT/"fits"),("prediction_freeze.json",OUT/"predictions")]:
        verify(OUT/manifest,folder)
    numerical = read(OUT/"oracle_audit.json")
    assert {r["seed"] for r in numerical}==set(D["seeds"]) and all(r["n_targets"]==6 for r in numerical)
    verified = []
    for seed in D["design_seeds"]:
        _,a,_ = score_one(TRAIN,seed,D["training_rho"],[schedules[-1]],D["selection_draws"],D["selection_noise_seed"])
        verified.append(a[:,1,0].mean(axis=-1))
    train_error = float(np.max(np.abs(np.mean(verified,axis=0)-read(OUT/"selected_times.json")["accuracy"])))
    assert train_error < 1e-12, train_error
    levels = D["test_rho"]
    worlds,trials = [],[]
    checks = 0
    for s in D["seeds"]:
        w,a,ncheck = score_one(OUT,s,levels,schedules,D["test_draws"],D["test_noise_seed"],True)
        worlds.append(w)
        trials.append(a)
        checks += ncheck
        print("Scored fresh network",s,flush=True)
    study = np.stack(trials)
    # Graph, correlation, rule, schedule, model, draw. Uncertainty is across graphs.
    graph_rows = np.array([[r["accuracy"] for r in w["targets"]] for w in worlds]).mean(axis=1)
    np.testing.assert_allclose(graph_rows,study.mean(axis=-1),rtol=0,atol=1e-12)
    ks = [levels.index(r) for r in D["training_rho"]]
    contrasts = []
    for tag,idx in [("mixture",ks)]+[(str(levels[i]),[i]) for i in ks]:
        for c,comp in enumerate(["even","iid"]):
            for m,model in enumerate(MODELS):
                x = study[:,idx,1,2,m].mean(axis=1)-study[:,idx,1,c,m].mean(axis=1)
                ds = x.mean(axis=1)
                mean = ds.mean()
                half = t.ppf(1-.05/(2*24),df=len(ds)-1)*ds.std(ddof=1)/np.sqrt(len(ds))
                direct = (graph_rows[:,idx,1,2,m]-graph_rows[:,idx,1,c,m]).mean(axis=1)
                np.testing.assert_allclose(ds,direct,atol=1e-12,rtol=0)
                ci = t.interval(1-.05/24,df=len(ds)-1,loc=direct.mean(),scale=direct.std(ddof=1)/np.sqrt(len(ds)))
                np.testing.assert_allclose(ci,[mean-half,mean+half],atol=1e-12,rtol=0)
                contrasts.append(dict(endpoint=tag,comparator=comp,model=model,gain=float(mean),
                     simultaneous_95=list(map(float,ci)),wins=int(sum(ds>0)),network_gains=ds.tolist(),
                     conditional_mc_se=float(x.mean(axis=0).std(ddof=1)/np.sqrt(x.shape[1]))))
    outcome = dict(schedule_manifest=digest(OUT/"schedule_freeze.json"),fits_manifest=digest(OUT/"fit_freeze.json"),
        templates_manifest=digest(OUT/"prediction_freeze.json"),score_code=digest(Path(__file__)),
        axes=["rho","scoring_rule","schedule","model"],levels=levels,rules=["euclidean","known_covariance"],
        schedules=["even","iid","correlated"],models=MODELS,indices=[s.tolist() for s in schedules],
        accuracy=study.mean(axis=(0,-1)).tolist(),contrasts=contrasts,worlds=worlds)
    dump(OUT/"scores.json",outcome)
    dump(OUT/"audit.json",dict(networks=len(worlds),targets=sum(len(w["targets"]) for w in worlds),
         training_accuracy_max_error=train_error,direct_classifications=checks,paired_intervals_verified=len(contrasts),
         max_full_simulator_error=max(r["max_error"] for r in numerical),scores_sha256=digest(OUT/"scores.json")))
    print("Mixture results")
    for r in contrasts[:6]:
        print(r["comparator"],r["model"],r["gain"],r["simultaneous_95"],r["wins"])


if __name__=="__main__":
    main()
