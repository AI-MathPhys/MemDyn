"""Blind identification on two noisy held-out records with a consistent source assignment."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest,t

from mixed_memory_data import digest,dump
from swap_replication_design import OUT,DESIGN,MODELS,SIGMA,exact_library,candidates

ALL=[*MODELS,"oracle"]
PROTOCOLS=("single","repeat","swap")
KINDS=("fast","slow","biphasic")


def verify(manifest,folder):
    for name,h in json.loads(manifest.read_text()).items():
        assert digest(folder/name)==h,name


def squared_scores(center,noise,lib):
    # Remove the query's common squared norm before comparing candidates.
    flat=lib.reshape(20,30)
    base=(flat*flat).sum(axis=1)-2*(flat@center)
    return (base[None,:]-2*noise@flat.T).reshape(len(noise),10,2)


def exact_pair(loss,correct):
    by_pair=loss.min(axis=-1)
    ties=np.abs(by_pair-by_pair.min(axis=-1,keepdims=True))<=1e-10
    return ties[:,correct]/ties.sum(axis=-1)


def classify(lib,ground,id_pair,role,n1,n2):
    mu=ground[id_pair,role]
    first=squared_scores(mu,n1,lib)
    repeat=first+squared_scores(mu,n2,lib)
    swap=first+squared_scores(ground[id_pair,1-role],n2,lib)[:,:,::-1]
    return [exact_pair(d,id_pair) for d in (first,repeat,swap)]


def forecast(future,truth,free,scale):
    err=((future[:,0]-future[:,1])-(truth["clean"]-truth["control"]))/scale
    noisy=((future[:,0]-future[:,1])-(truth["noisy"]-truth["noisy0"]))/scale
    mask=np.broadcast_to(free[:,None,:],err.shape)
    return dict(unforced_mse=float((err[mask]**2).mean()),
                noisy_unforced_mse=float((noisy[mask]**2).mean()),
                absolute_mse=float((((future[:,0]-truth["clean"])/scale)**2).mean()))


def one_network(seed):
    with np.load(OUT/"truth"/f"{seed}.npz") as f:
        truth=dict(f)
    with np.load(OUT/"source"/f"{seed}.npz") as f:
        scale=f["scale"]
    with np.load(OUT/"inputs"/f"{seed}.npz") as f:
        free=~np.any((f["U"]!=0)|f["C"],axis=1)
    libs={}; forecasts={}
    for m in MODELS:
        with np.load(OUT/"predictions"/f"{m}_{seed}.npz") as f:
            libs[m]=f["library"]/SIGMA
            forecasts[m]=forecast(f["future"],truth,free,scale)
    draw_count=DESIGN["draws"]
    targets=[]; arrays=np.zeros((len(ALL),3,draw_count))
    for j in range(6):
        # Standardized conditional Gaussian noise. Each target/history/role has
        # independent noise, and common random numbers pair all the comparisons.
        rng=np.random.default_rng(np.random.SeedSequence([DESIGN["noise_seed_offset"],seed,j]))
        correct=candidates(j)[0].index(tuple(sorted(truth["parents"][j])))
        ground=exact_library(truth["curves"],j)/SIGMA
        stack={m:libs[m][:,j] for m in MODELS}
        stack["oracle"]=np.broadcast_to(ground,(4,10,2,30))
        sample=np.zeros_like(arrays); clean=np.zeros((len(ALL),3))
        for phase in range(4):
            for role in (0,1):
                n1,n2=rng.standard_normal((2,draw_count,30))
                for i,m in enumerate(ALL):
                    result=classify(stack[m][phase],ground,correct,role,n1,n2)
                    sample[i]+=np.stack(result)/8
                    noiseless=classify(stack[m][phase],ground,correct,role,np.zeros((1,30)),np.zeros((1,30)))
                    clean[i]+=np.array(noiseless).ravel()/8
        assert np.isclose(clean[-1,2],1.),(seed,j)
        arrays+=sample/6
        target=dict(target=j,parents=truth["parents"][j].tolist(),
                    kinetics="/".join(KINDS[i] for i in sorted(truth["kinds"][j])),
                    opposing=bool(np.prod(truth["weight"][j])<0),
                    accuracy={m:dict(zip(PROTOCOLS,map(float,sample[i].mean(axis=-1)))) for i,m in enumerate(ALL)},
                    clean={m:dict(zip(PROTOCOLS,map(float,clean[i]))) for i,m in enumerate(ALL)})
        targets.append(target)
    return dict(seed=seed,targets=targets,forecasts=forecasts,
                accuracy={m:dict(zip(PROTOCOLS,map(float,arrays[i].mean(axis=-1)))) for i,m in enumerate(ALL)}),arrays


def paired_result(difference):
    n=len(difference)
    crit=t.ppf(1-.05/(2*3),df=n-1)
    mean=float(np.mean(difference))
    half=float(crit*np.std(difference,ddof=1)/np.sqrt(n))
    wins=int((difference>0).sum());losses=int((difference<0).sum())
    return dict(mean=mean,simultaneous_95=[mean-half,mean+half],wins=wins,ties=n-wins-losses,
                sign_p=float(binomtest(wins,wins+losses,.5,alternative="greater").pvalue) if wins+losses else 1.,
                by_network=difference.tolist())


def main():
    verify(OUT/"data_freeze.json",OUT)
    verify(OUT/"fit_freeze.json",OUT/"fits")
    verify(OUT/"prediction_freeze.json",OUT/"predictions")
    worlds=[];trials=[]
    for seed in DESIGN["seeds"]:
        w,a=one_network(seed);worlds.append(w);trials.append(a)
        print("Scored all six targets",seed,flush=True)
    a=np.stack(trials)
    # world,model,protocol,draw. Network-cluster and conditional Monte Carlo
    # summaries use different axes. Only the former governs superiority.
    contrasts=np.stack([a[:,0,2]-a[:,0,1],a[:,0,2]-a[:,1,2],a[:,0,2]-a[:,2,2]])
    comparisons=dict()
    for name,d in zip(["swap_vs_repeat","learned_vs_fixed","learned_vs_basis"],contrasts):
        comparisons[name]=paired_result(d.mean(axis=-1))
        comparisons[name]["conditional_mc_95_halfwidth"]=float(1.96*d.mean(axis=0).std(ddof=1)/np.sqrt(DESIGN["draws"]))
    ordered=sorted(comparisons,key=lambda k:comparisons[k]["sign_p"])
    floor=0.
    for i,name in enumerate(ordered):
        floor=max(floor,min(1.,(3-i)*comparisons[name]["sign_p"]))
        comparisons[name]["holm_sign_p"]=floor
    overall={m:dict(zip(PROTOCOLS,map(float,a[:,i].mean(axis=(0,2))))) for i,m in enumerate(ALL)}
    groups={"all":lambda row:True,"opposing":lambda row:row["opposing"],"aligned":lambda row:not row["opposing"],
            "fast/fast opposing":lambda row:row["opposing"] and row["kinetics"]=="fast/fast"}
    for kind in sorted(set(row["kinetics"] for w in worlds for row in w["targets"])):
        groups[kind]=lambda row,k=kind:row["kinetics"]==k
    summary={}
    for name,keep in groups.items():
        eligible=[[row for row in w["targets"] if keep(row)] for w in worlds]
        eligible=[rows for rows in eligible if rows]
        if eligible:
            summary[name]=dict(networks=len(eligible),targets=sum(map(len,eligible)),
                means={m:{k:float(np.mean([np.mean([r["accuracy"][m][k] for r in rows]) for rows in eligible]))
                          for k in PROTOCOLS} for m in ALL})
        else:
            summary[name]=dict(networks=0,targets=0,means={})
    forecast_means={m:{k:float(np.mean([w["forecasts"][m][k] for w in worlds])) for k in worlds[0]["forecasts"][m]} for m in MODELS}
    dump(OUT/"scores.json",dict(protocol=digest(OUT/"protocol_lock.json"),scorer=digest(Path(__file__)),
         overall=overall,primary=comparisons,subgroups=summary,forecasts=forecast_means,worlds=worlds))
    print("OVERALL",json.dumps(overall))
    for k,r in comparisons.items(): print(k,r["mean"],r["simultaneous_95"],r["wins"],flush=True)


if __name__=="__main__":
    main()

