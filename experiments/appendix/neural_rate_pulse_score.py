"""Freeze predictions and evaluate direct two-source interventions under the locked noise model."""
import json
import sys

import numpy as np
from scipy.stats import t

from cancelling_pulse_templates import candidates
from mixed_memory_data import digest,dump
from neural_rate_pulse_data import D,ORDERS,OUT,PRIOR,cases,lock,now,pulses,read,simulate,world
from neural_rate_pulse_fit import functions,seal
from strength_swap_temporal_noise import two_record_library


def predict():
    seal()
    rows=cases("test")
    u=pulses(rows).astype("float32")
    folder=OUT/"predictions"
    folder.mkdir(exist_ok=True)
    for model in D["models"]:
        run=functions(model)[0]
        fine=functions(model,4)[0]
        for seed in D["seeds"]:
            for regime in D["regimes"]:
                key=f"{seed}_{regime}_{model}.npz"
                dest=folder/key
                if dest.exists():
                    continue
                with np.load(OUT/"fits"/key) as f:
                    theta=f["theta"]
                pred=np.asarray(run(theta,u))
                refine=np.asarray(fine(theta,u))
                assert pred.shape==(len(rows),48,6) and np.isfinite(pred).all() and np.isfinite(refine).all()
                np.savez_compressed(dest,trajectory=pred,refinement_rmse=np.sqrt(np.mean((pred-refine)**2)),
                                    refinement_max=np.abs(pred-refine).max())
        print("Predictions",model,flush=True)
    hashes={p.name:digest(p) for p in sorted(folder.glob("*.npz"))}
    assert len(hashes)==len(D["seeds"])*len(D["regimes"])*len(D["models"])
    path=OUT/"prediction_freeze.json"
    if path.exists():
        assert read(path.name)["predictions"]==hashes
    else:
        assert not (OUT/"test_opened.json").exists()
        dump(path,dict(frozen_utc=now(),predictions=hashes,fits=digest(OUT/"fit_freeze.json")))


def identification(lib,mu,pair,z,priority,white):
    templates=two_record_library(lib@white)
    obs=np.concatenate(tuple(mu+z),axis=1)
    distances=(templates**2).sum(axis=1)-2*obs@templates.T
    pair_losses=np.minimum(distances[:,::2],distances[:,1::2])
    tied=pair_losses<=pair_losses.min(axis=1,keepdims=True)+1e-10
    which=np.argmin(np.where(tied,priority,2.),axis=1)
    return int(np.sum(which==pair))


def score():
    lock()
    frozen=read("prediction_freeze.json")
    assert frozen["fits"]==digest(OUT/"fit_freeze.json") and all(
        digest(OUT/"predictions"/k)==v for k,v in frozen["predictions"].items())
    gate=OUT/"test_opened.json"
    if not gate.exists():
        dump(gate,dict(utc=now(),predictions=digest(OUT/"prediction_freeze.json")))
    assert read(gate.name)["predictions"]==digest(OUT/"prediction_freeze.json")
    assert read(gate.name)["utc"]>=frozen["frozen_utc"]
    spec=D["test"]
    n=spec["draws"]
    sel=json.loads((PRIOR/"selected_times.json").read_text())
    ix=np.array(sel["free"])
    dist=abs(ix[:,None]-ix)
    params=sel["control_parameters"]
    white=[np.linalg.inv(np.linalg.cholesky(p["contrast_sd"]**2*p["rho"]**dist)).T for p in params]
    noise=[np.sqrt(2)*spec["noise_sd_per_arm"]*np.linalg.cholesky(rho**dist).T for rho in spec["rho"]]
    rows=cases("test")
    ns,nr,nm=len(D["seeds"]),len(D["regimes"]),len(D["models"])
    # network, regime, protocol, model (including oracle), target, metric.
    metrics=np.zeros((ns,nr,4,nm+1,6,4))
    counts=np.zeros((ns,nr,4,nm+1,6,3),dtype=int)
    refinements=[]
    for k,seed in enumerate(D["seeds"]):
        w=world(seed)
        for g,regime in enumerate(D["regimes"]):
            truth=simulate(w,regime,rows)
            fine=simulate(w,regime,rows,.0125)
            truth_error=float(abs(truth-fine).max())
            assert truth_error<2e-6
            preds=[]
            solvers=[]
            for model in D["models"]:
                with np.load(OUT/"predictions"/f"{seed}_{regime}_{model}.npz") as f:
                    preds.append(f["trajectory"].astype(float))
                    solvers.append([float(f["refinement_rmse"]),float(f["refinement_max"])])
            refinements.append(dict(seed=seed,regime=regime,truth_max=truth_error,fits=solvers))
            preds.append(truth)
            for p,block in enumerate(rows.reshape(4,30,5)):
                length=int(block[0,0])
                assert list(map(tuple,block[:,3:].astype(int)))==ORDERS
                for j,both in enumerate(w["parents"]):
                    pairs,ordered=candidates(j)
                    pairs_index=pairs.index(tuple(sorted(both)))
                    positions=np.array([p*30+ORDERS.index(order) for order in ordered]).reshape(10,2)
                    oracle=truth[positions,:,j]
                    real=oracle[pairs_index]
                    rng=np.random.default_rng([spec["innovation_seed"],seed,p,j])
                    candidate_means=[]
                    for m,response in enumerate(preds):
                        target=response[positions,:,j]
                        delta=target[pairs_index]-real
                        metrics[k,g,p,m,j,:3]=[(delta[:,:length+30]**2).mean(),
                                                (delta[:,length+ix]**2).mean(),(delta[:,length:length+30]**2).mean()]
                        candidate_means.append(target[:,:,length+ix])
                    for role in (0,1):
                        innovations=rng.standard_normal((2,n,5))
                        priority=rng.random((n,10))
                        for h,(chol,wt) in enumerate(zip(noise,white)):
                            mu=(real[[role,1-role]][:,length+ix]@wt)[:,None,:]
                            z=innovations@chol@wt
                            for m,lib in enumerate(candidate_means):
                                counts[k,g,p,m,j,h]+=identification(lib,mu,pairs_index,z,priority,wt)
                    metrics[k,g,p,:,j,3]=counts[k,g,p,:,j].sum(axis=-1)/(2*len(noise)*n)
            print("Scored",seed,regime,flush=True)
    raw=OUT/"test_metrics.npz"
    np.savez_compressed(raw,metrics=metrics,correct_by_rho=counts,design=rows,seeds=D["seeds"])
    nets=metrics.mean(axis=(2,4))
    comparisons=[]
    crit=t.ppf(1-.05/(2*6),ns-1)
    for g,regime in enumerate(D["regimes"]):
        rows_out=[]
        for e in (0,1,3):
            baseline=nets[:,g,1,e]
            neural=nets[:,g,2,e]
            diff=neural-baseline if e==3 else np.log(neural/baseline)
            mean=diff.mean()
            half=crit*diff.std(ddof=1)/np.sqrt(ns)
            bounds=np.array([mean-half,mean+half])
            favorable=(diff>0) if e==3 else (diff<0)
            rows_out.append(dict(endpoint=["full_mse","tail_mse","dense_tail_mse","recovery"][e],
                           effect=float(mean if e==3 else np.exp(mean)),
                           ci=(bounds if e==3 else np.exp(bounds)).tolist(),favorable_networks=int(favorable.sum())))
        comparisons.append(rows_out)
    passed=bool(comparisons[1][0]["ci"][1]<1 and comparisons[1][1]["ci"][1]<1 and comparisons[1][2]["ci"][0]>-.01)
    dump(OUT/"test_scores.json",dict(scored_utc=now(),predictions=digest(OUT/"prediction_freeze.json"),
         metrics=digest(raw),models=D["models"]+["oracle"],axes=["full_mse","five_time_tail_mse","dense_tail_mse","recovery"],
         regimes=D["regimes"],means=nets.mean(axis=0).tolist(),by_protocol=metrics.mean(axis=(0,4)).tolist(),
         comparisons=comparisons,passed=passed,refinements=refinements,draws_per_model_regime=ns*4*6*2*3*n))
    print("Decision",passed,comparisons,flush=True)


if __name__=="__main__":
    for arg in sys.argv[1:]:
        {"predict":predict,"score":score}[arg]()
