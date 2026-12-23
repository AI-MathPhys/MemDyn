"""Transfer the locked RTN2 rate-input protocol, fitting each other reporter separately."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import msn2_rtn2_rate_inputs as ref

single, repeat = ref.single, ref.repeat
OUT = repeat.OUT.parent / "msn2_six_promoter_rates"
DESIGN = repeat.read(OUT / "design.json")
GENES, MODELS, SEEDS = DESIGN["promoters"], DESIGN["models"], ref.SEEDS


def lock(create=False):
    ref.lock()
    parent = single.sha(ref.OUT/"lock.json")
    assert parent == DESIGN["parent_lock"]
    assert GENES == [g for g in single.GENES if g != "RTN2"] and MODELS == ref.MODELS
    spec = dict(design=single.sha(OUT/"design.json"), code=single.sha(Path(__file__)), parent=parent,
                source=single.sha(single.OUT/"training.npz"), frozen=single.sha(ref.prev.WEIGHTS))
    path = OUT/"lock.json"
    if path.exists():
        assert repeat.read(path)["spec"] == spec
    else:
        assert create and not (OUT/"fits").exists()
        single.save_json(path,dict(utc=single.stamp(),spec=spec))


def fit_path(gene, model, seed):
    return OUT / "fits" / f"{gene}_{model}_{seed}.npz"


def readout(gene, seed):
    j = single.GENES.index(gene)
    p = ref.prev.archived(seed)
    return p["direct"][0,j], p["mix"][:,j], .1+jax.nn.softplus(p["decay"][j])


def read_fit(gene, model, seed):
    path = fit_path(gene, model, seed)
    meta = repeat.read(path.with_suffix(".json"))
    assert meta["lock"] == single.sha(OUT/"lock.json") and meta["fit"] == single.sha(path)
    assert (meta["gene"],meta["model"],meta["seed"]) == (gene,model,seed)
    with np.load(path) as f:
        return f["rates"],meta


def fit(model, seeds, genes):
    lock()
    (OUT/"fits").mkdir(exist_ok=True)
    # Reuse the exact stage values, schedule weights, solver and optimizer of the RTN2 comparison.
    stages,_,weights = ref.source()
    with np.load(single.OUT/"training.npz") as f:
        y = f["y"].astype(np.float32)
        np.testing.assert_array_equal(f["promoters"],single.GENES)
    chunk,loss = ref.optimizer(model)
    for gene in genes:
        target = y[:,:,single.GENES.index(gene)]
        for seed in seeds:
            path = fit_path(gene,model,seed)
            receipt = path.with_suffix(".json")
            if receipt.exists():
                read_fit(gene,model,seed)
                continue
            f = readout(gene,seed)
            params,losses = [],[]
            for theta in ref.starts(model,seed):
                state = theta,jnp.zeros_like(theta),jnp.zeros_like(theta),jnp.array(0.,dtype=jnp.float32)
                for _ in range(ref.UPDATES//ref.CHUNK):
                    state = chunk(state,f,stages,target,weights)
                theta = np.asarray(state[0])
                assert int(state[-1]) == ref.UPDATES and np.isfinite(theta).all()
                params.append(theta)
                losses.append(float(loss(theta,f,stages,target,weights)))
            assert np.isfinite(losses).all()
            chosen = int(np.argmin(losses))
            np.savez_compressed(path,rates=np.stack(params))
            single.save_json(receipt,dict(utc=single.stamp(),fit=single.sha(path),lock=single.sha(OUT/"lock.json"),
                       gene=gene,model=model,seed=seed,updates=ref.UPDATES,starts=ref.prev.STARTS,
                       losses=losses,chosen=chosen,parameters=params[0].size))
            print(gene,model,seed,ref.prev.STARTS[chosen],round(losses[chosen],6),flush=True)


def predict():
    lock()
    ref.prev.parent_check()
    with np.load(repeat.OUT/"predictions.npz") as f:
        drivers = f["drivers"]
    grids = {steps:ref.drive_grid(drivers,steps) for steps in (ref.STEPS,2*ref.STEPS)}
    forecasts,receipts = {},{}
    for model in MODELS:
        for gene in GENES:
            for seed in SEEDS:
                rates,_ = read_fit(gene,model,seed)
                key = f"{gene}_{model}_{seed}"
                receipts[key] = single.sha(fit_path(gene,model,seed).with_suffix(".json"))
                for steps,grid in grids.items():
                    solver,_ = ref.solver(model,steps)
                    forecasts[f"{key}_{steps}"] = np.stack([solver(theta,readout(gene,seed),grid) for theta in rates])
    assert all(np.isfinite(v).all() for v in forecasts.values())
    path = OUT/"predictions.npz"
    seal = OUT/"seal.json"
    if seal.exists():
        prior=repeat.read(seal)
        assert prior["predictions"]==single.sha(path) and prior["receipts"]==receipts
        with np.load(path) as f:
            for k,v in forecasts.items():
                np.testing.assert_allclose(f[k],v,rtol=1e-5,atol=2e-6)
        return
    np.savez_compressed(path,**forecasts)
    single.save_json(seal,dict(utc=single.stamp(),predictions=single.sha(path),receipts=receipts,
                     lock=single.sha(OUT/"lock.json"),drivers=ref.prev.DESIGN["parent_forecasts"]))


def score():
    lock()
    ref.prev.parent_check()
    seal=repeat.read(OUT/"seal.json")
    assert seal["predictions"]==single.sha(OUT/"predictions.npz") and seal["lock"]==single.sha(OUT/"lock.json")
    repeat.verify(repeat.read(repeat.OUT/"inputs.json"),repeat.RAW)
    off=[repeat.last_off(s) for s in repeat.SCHEDULES]
    with np.load(single.OUT/"training.npz") as f:
        scales=f["scales"]
    results={}
    with np.load(OUT/"predictions.npz") as file:
        for gene in GENES:
            truth=np.stack([repeat.measured(s,gene,"YFP_molecules",single.OBS) for s in repeat.SCHEDULES])/scales[single.GENES.index(gene)]
            def metric(pred,horizon=np.inf):
                return repeat.mse_by_schedule((pred-truth)[:,:,None],off,horizon)[:,0]
            results[gene]={}
            for model in MODELS:
                keys=[f"{gene}_{model}_{seed}" for seed in SEEDS]
                for seed,key in zip(SEEDS,keys):
                    assert seal["receipts"][key]==single.sha(fit_path(gene,model,seed).with_suffix(".json"))
                metas=[read_fit(gene,model,seed)[1] for seed in SEEDS]
                selected=[m["chosen"] for m in metas]
                candidates=np.stack([file[f"{key}_{ref.STEPS}"] for key in keys])
                seeds=candidates[np.arange(len(SEEDS)),selected]
                ens=seeds.mean(axis=0)
                finer=np.mean([file[f"{key}_{2*ref.STEPS}"][i] for key,i in zip(keys,selected)],axis=0)
                per=metric(ens)
                results[gene][model]=dict(mse=per.mean(),per_schedule=per.tolist(),first40=metric(ens,40).mean(),
                      half_step=metric(finer).mean(),seed_mse=[metric(v).mean() for v in seeds],
                      source_seed_mse=[m["losses"][i] for m,i in zip(metas,selected)],
                      start_mse=[metric(v).mean() for v in candidates.mean(axis=0)])
    single.save_json(OUT/"scores.json",dict(utc=single.stamp(),seal=single.sha(OUT/"seal.json"),
            schedules=repeat.SCHEDULES,last_off=off,models=MODELS,genes=GENES,results=results))
    for g,data in results.items():
        print(g,[round(v["mse"],6) for v in data.values()])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["lock","fit","predict","score"])
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    p.add_argument("--genes",nargs="+",choices=GENES,default=GENES)
    a=p.parse_args()
    if a.action=="lock":
        lock(True)
    elif a.action=="fit":
        if a.model is None:
            p.error("--model is required for fit")
        fit(a.model,a.seeds,a.genes)
    else:
        {"predict":predict,"score":score}[a.action]()
