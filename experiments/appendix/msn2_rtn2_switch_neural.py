"""Fit and compare a crossed switch × neural rate law on the frozen RTN2 readout."""
import argparse
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

import fit_real_washout as ode
import msn2_pulse_data as single
import msn2_repeated_pulses as repeat
from fit_msn2_pulse import DT

OUT = repeat.OUT.parent / "msn2_rtn2_switch_neural"
DESIGN = repeat.read(OUT / "design.json")
MODELS = DESIGN["models"]
SEEDS = DESIGN["seeds"]
TARGET = single.GENES.index("RTN2")
N = len(single.GENES)
BASE = "neural_rate_gw"
WEIGHTS = single.OUT / f"final_{BASE}.npz"
STARTS = ("archived", "original_init", "dispersed")
ode.TIME = np.r_[0., single.OBS / 60]


def lock(create=False):
    repeat.lock()
    path = OUT / "lock.json"
    spec = dict(design=single.sha(OUT/"design.json"), code=single.sha(Path(__file__)),
                weights=single.sha(WEIGHTS), training=single.sha(single.OUT/"training.npz"),
                parent_seal=single.sha(single.OUT/"prediction_seal.json"))
    if path.exists():
        assert repeat.read(path)["spec"] == spec
    else:
        assert create and not list(OUT.glob("fit*.npz"))
        single.save_json(path,dict(utc=single.stamp(),spec=spec))


def archived(seed):
    _, unpack = ravel_pytree(ode.initial(BASE,N,seed))
    with np.load(WEIGHTS) as f:
        return unpack(f[f"weights_{seed}"])


def fields(model):
    ks = ["rate"]
    if model in ("switch_only", "full"):
        ks.append("on")
    if model in ("neural_only", "full"):
        ks.extend(["input", "bias", "output"])
    return ks


def fixed(p):
    return {k:p[k] for k in ("direct","mix","decay")}


def starts(model, seed, parent):
    init = ode.initial(BASE,N,seed)
    third = ode.initial(BASE,N,seed+1033)
    rng = np.random.default_rng(seed+1033)
    third["rate"] = np.asarray(np.log((3.-.05)/(14.-3.))+rng.normal(0,.6,3),np.float32)
    third["on"] = np.asarray(rng.normal(0,.2,3),np.float32)
    third["output"] = np.asarray(rng.normal(0,.12,(3,4)),np.float32)
    return [ravel_pytree({k:p[k] for k in fields(model)})[0] for p in (parent,init,third)]


@lru_cache(None)
def solver(model,dt):
    template = ode.initial(BASE,N,0)
    _, unpack = ravel_pytree({k:template[k] for k in fields(model)})
    use_neural = model in ("neural_only","full")
    family = BASE if use_neural else "two_rate_gw"
    original,_ = ode.functions(family,N,dt)
    def predict(theta, fixed_weights, inputs):
        rate = unpack(theta)
        if "on" not in rate:
            rate = dict(rate, on=jnp.zeros_like(rate["rate"]))
        params,_ = ravel_pytree(dict(**fixed_weights, **rate))
        return original(params,inputs)[:,:,TARGET]
    return jax.jit(predict), unpack


@lru_cache(None)
def optimizer(model):
    forward,_ = solver(model,DT)
    def mse(theta, frozen, inputs, targets, weights):
        error = forward(theta,frozen,inputs)-targets
        return jnp.sum(weights*error**2)
    def train(theta,frozen,inputs,targets,weights):
        def update(i,state):
            theta,m,v=state
            g=jax.grad(mse)(theta,frozen,inputs,targets,weights)
            g*=jnp.minimum(1.,4./(jnp.linalg.norm(g)+1e-9))
            step=i+1
            m=.9*m+.1*g
            v=.999*v+.001*g*g
            lr=.0008+.0082*(1+jnp.cos(jnp.pi*step/2400))/2
            theta-=lr*(m/(1-.9**step))/(jnp.sqrt(v/(1-.999**step))+1e-8)
            return theta,m,v
        return jax.lax.fori_loop(0,2400,update,(theta,jnp.zeros_like(theta),jnp.zeros_like(theta)))[0]
    return jax.jit(train),jax.jit(mse)


def fit(model):
    lock()
    assert model in MODELS and DESIGN["updates"]==2400
    receipt=OUT/f"fit_{model}.json"
    dest=receipt.with_suffix(".npz")
    if receipt.exists():
        meta=repeat.read(receipt)
        assert meta["lock"]==single.sha(OUT/"lock.json") and meta["fit"]==single.sha(dest)
        return
    with np.load(single.OUT/"training.npz") as f:
        np.testing.assert_array_equal(f["train"],single.TRAIN)
        np.testing.assert_array_equal(f["promoters"],single.GENES)
        assert len(single.TRAIN)==16 and single.HELD not in single.TRAIN
        u=single.inputs(f["tf"][:len(single.TRAIN)],DT)
        y=f["y"][:,:,TARGET].astype(np.float32)
    mask=np.stack([single.OBS>t for t,_ in single.TRAIN])
    weights=(mask/(mask.sum(axis=1,keepdims=True)*len(single.TRAIN))).astype(np.float32)
    train,mse=optimizer(model)
    info,arrays={},{}
    for seed in SEEDS:
        parent=archived(seed)
        f=fixed(parent)
        candidates=starts(model,seed,parent)
        losses=[]
        for k,theta in enumerate(candidates):
            after=train(theta,f,u,y,weights)
            theta=np.asarray(after)
            assert np.isfinite(theta).all()
            arrays[f"rates_{seed}_{k}"]=theta
            losses.append(float(mse(after,f,u,y,weights)))
        best=int(np.argmin(losses))
        info[str(seed)]=dict(chosen=best,starts=STARTS,source_mse=losses,parameters=len(theta))
        print(model,seed,"best",STARTS[best],"source MSE",np.round(losses,6),flush=True)
    np.savez_compressed(dest,**arrays)
    single.save_json(receipt,dict(utc=single.stamp(),lock=single.sha(OUT/"lock.json"),
                                  fit=single.sha(dest),seeds=info))


def parent_check():
    seal=repeat.read(repeat.OUT/"prediction_seal.json")
    assert seal["predictions"]==DESIGN["parent_forecasts"]==single.sha(repeat.OUT/"predictions.npz")
    assert seal["raw"]==single.sha(repeat.OUT/"inputs.json") and seal["lock"]==single.sha(repeat.OUT/"lock.json")


def predict():
    lock()
    parent_check()
    with np.load(repeat.OUT/"predictions.npz") as f:
        drivers=f["drivers"]
        original=f[BASE+"_seeds"][:,:,:,TARGET]
    arrays, receipts={},{}
    for model in MODELS:
        meta=repeat.read(OUT/f"fit_{model}.json")
        weights=OUT/f"fit_{model}.npz"
        assert meta["lock"]==single.sha(OUT/"lock.json") and meta["fit"]==single.sha(weights)
        receipts[model]=single.sha(OUT/f"fit_{model}.json")
        with np.load(weights) as trained:
            for si,seed in enumerate(SEEDS):
                parent=archived(seed)
                frozen=fixed(parent)
                for dt,suffix in [(DT,""),(DT/2,"_fine")]:
                    net,_=solver(model,dt)
                    u=single.inputs(drivers,dt)
                    if model=="full" and not suffix:
                        init=starts(model,seed,parent)[0]
                        np.testing.assert_allclose(net(init,frozen,u),original[si],rtol=2e-5,atol=2e-6)
                    pred=np.stack([np.asarray(net(trained[f"rates_{seed}_{k}"],frozen,u)) for k in range(len(STARTS))])
                    assert np.isfinite(pred).all()
                    arrays[f"{model}_{seed}{suffix}"]=pred
    dest=OUT/"predictions.npz"
    seal=OUT/"seal.json"
    if seal.exists():
        prev=repeat.read(seal)
        assert prev["fits"]==receipts and prev["predictions"]==single.sha(dest)
        with np.load(dest) as prior:
            for k,v in arrays.items():
                np.testing.assert_allclose(prior[k],v,atol=2e-6,rtol=2e-5)
        return
    np.savez_compressed(dest,**arrays)
    single.save_json(seal,dict(utc=single.stamp(),lock=single.sha(OUT/"lock.json"),fits=receipts,
                               predictions=single.sha(dest),parent=DESIGN["parent_forecasts"]))


def score():
    lock()
    parent_check()
    seal=repeat.read(OUT/"seal.json")
    assert seal["lock"]==single.sha(OUT/"lock.json") and seal["predictions"]==single.sha(OUT/"predictions.npz")
    repeat.verify(repeat.read(repeat.OUT/"inputs.json"),repeat.RAW)
    with np.load(single.OUT/"training.npz") as f:
        scale=f["scales"][TARGET]
    y=np.stack([repeat.measured(s,"RTN2","YFP_molecules",single.OBS) for s in repeat.SCHEDULES])/scale
    off=[repeat.last_off(s) for s in repeat.SCHEDULES]
    def by_schedule(pred,horizon=np.inf):
        return repeat.mse_by_schedule((pred-y)[:,:,None],off,horizon)[:,0]
    models={}
    with np.load(OUT/"predictions.npz") as preds:
        for model in MODELS:
            file=OUT/f"fit_{model}.json"
            assert seal["fits"][model]==single.sha(file)
            fits=repeat.read(file)["seeds"]
            chosen=[fits[str(seed)]["chosen"] for seed in SEEDS]
            all_starts=np.array([preds[f"{model}_{s}"] for s in SEEDS])
            traces=all_starts[np.arange(len(SEEDS)),chosen]
            fine=np.mean([preds[f"{model}_{s}_fine"][k] for s,k in zip(SEEDS,chosen)],axis=0)
            ens=np.mean(traces,axis=0)
            per=by_schedule(ens)
            source=[fits[str(s)]["source_mse"][k] for s,k in zip(SEEDS,chosen)]
            models[model]=dict(primary=per.mean(),by_schedule=per.tolist(),source_per_seed=source,
                               first40=by_schedule(ens,40).mean(),half_step=by_schedule(fine).mean(),
                               per_seed=[by_schedule(v).mean() for v in traces],
                               start_sensitivity={k:by_schedule(v).mean() for k,v in zip(STARTS,all_starts.mean(axis=0))})
    single.save_json(OUT/"scores.json",dict(utc=single.stamp(),seal=single.sha(OUT/"seal.json"),models=models,
                     schedules=repeat.SCHEDULES,last_off=off))
    for k,v in models.items():
        print(k,round(v["primary"],6),np.round(v["by_schedule"],5))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["lock","fit","predict","score"])
    p.add_argument("model",nargs="?",choices=MODELS)
    args=p.parse_args()
    if args.action=="fit":
        fit(args.model)
    elif args.action=="lock":
        lock(create=True)
    else:
        {"predict":predict,"score":score}[args.action]()
