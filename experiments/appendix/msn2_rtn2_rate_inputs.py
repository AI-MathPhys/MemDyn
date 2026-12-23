"""Frozen-readout rate-input ablation with refined RK4 for training and scoring."""
import argparse
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

import msn2_rtn2_switch_neural as prev

single, repeat = prev.single, prev.repeat
OUT = repeat.OUT.parent / "msn2_rtn2_rate_inputs"
DESIGN = repeat.read(OUT / "design.json")
MODELS = DESIGN["models"]
ROWS = {"constant": (), "activity": (0,), "memory": (1,2), "both": (0,1,2)}
SEEDS = prev.SEEDS
J = prev.TARGET
STEPS = 8
UPDATES = 2400
CHUNK = 200


def lock(create=False):
    prev.lock()
    path = OUT / "lock.json"
    spec = dict(design=single.sha(OUT/"design.json"), code=single.sha(Path(__file__)),
                weights=single.sha(prev.WEIGHTS), training=single.sha(single.OUT/"training.npz"),
                parent=single.sha(prev.OUT/"lock.json"))
    if path.exists():
        assert repeat.read(path)["spec"] == spec
    else:
        assert create and not list(OUT.glob("fit_*.npz"))
        single.save_json(path,dict(utc=single.stamp(),spec=spec))


def drive_grid(drivers, steps):
    # Store tanh of each linearly interpolated stage value. The two middle RK stages share a driver.
    q = np.arange(steps)/steps
    lo = drivers[:,:-1,None]
    delta = np.diff(drivers,axis=1)[:,:,None]
    def at(offset):
        return np.tanh(lo+delta*(q+offset/steps)).reshape(len(drivers),-1).T
    return np.stack([at(0.),at(.5),at(1.)],axis=-1).astype(np.float32)


def active(p,model):
    rate = {"rate":p["rate"]}
    if ROWS[model]:
        rate.update(input=p["input"][np.array(ROWS[model])],bias=p["bias"],output=p["output"])
    return rate


def starts(model,seed):
    _,unpack = prev.solver("neural_only",prev.DT)
    candidates = prev.starts("neural_only",seed,prev.archived(seed))
    return [ravel_pytree(active(unpack(th),model))[0] for th in candidates]


def fixed(seed):
    p = prev.archived(seed)
    return p["direct"][0,J],p["mix"][:,J],.1+jax.nn.softplus(p["decay"][J])


@lru_cache(None)
def solver(model,steps):
    template = active(prev.ode.initial(prev.BASE,prev.N,0),model)
    _,unpack = ravel_pytree(template)
    dt = 2.5 / (60*steps)
    def forward(theta, frozen, stages):
        p = unpack(theta)
        direct,mix,decay = frozen
        def rhs(state, a):
            z,h,y = state
            logits = p["rate"]
            if ROWS[model]:
                v = p["bias"]
                for k,row in enumerate(ROWS[model]):
                    feature = (a[:,None],z,h)[row]
                    v = v + feature[...,None]*p["input"][k]
                # An activity-only hidden representation broadcasts to the three output channels.
                logits = logits + (jnp.tanh(v)*p["output"]).sum(axis=-1)
            rate = .05+13.95*jax.nn.sigmoid(logits)
            return rate*(a[:,None]-z), rate*(z-h), a*direct + h@mix - decay*y
        def advance(state, inputs):
            a,b,c = inputs.T
            k1 = rhs(state,a)
            k2 = rhs(jax.tree.map(lambda x,k:x+dt/2*k,state,k1),b)
            k3 = rhs(jax.tree.map(lambda x,k:x+dt/2*k,state,k2),b)
            k4 = rhs(jax.tree.map(lambda x,k:x+dt*k,state,k3),c)
            state = jax.tree.map(lambda x,i,j,k,l:x+dt/6*(i+2*j+2*k+l),state,k1,k2,k3,k4)
            return state,state[-1]
        n = stages.shape[1]
        zero = jnp.zeros((n,3),theta.dtype)
        _,ys = jax.lax.scan(advance,(zero,zero,jnp.zeros(n,theta.dtype)),stages)
        return ys[2*steps-1::2*steps].T
    return jax.jit(forward),unpack


@lru_cache(None)
def optimizer(model):
    forward,_ = solver(model,STEPS)
    def loss(theta,f,stages,target,weights):
        return jnp.sum((forward(theta,f,stages)-target)**2*weights)
    def chunk(state,f,stages,target,weights):
        def update(_,state):
            theta,m,v,step=state
            g=jax.grad(loss)(theta,f,stages,target,weights)
            g*=jnp.minimum(1.,4./(jnp.linalg.norm(g)+1e-9))
            step+=1
            m=.9*m+.1*g
            v=.999*v+.001*g*g
            lr=.0008+.0082*(1+jnp.cos(jnp.pi*step/UPDATES))/2
            theta-=lr*(m/(1-.9**step))/(jnp.sqrt(v/(1-.999**step))+1e-8)
            return theta,m,v,step
        return jax.lax.fori_loop(0,CHUNK,update,state)
    return jax.jit(chunk),jax.jit(loss)


def source():
    with np.load(single.OUT/"training.npz") as f:
        np.testing.assert_array_equal(f["train"],single.TRAIN)
        np.testing.assert_array_equal(f["promoters"],single.GENES)
        assert len(single.TRAIN)==16 and single.HELD not in single.TRAIN
        stages=drive_grid(f["tf"][:len(single.TRAIN)],STEPS)
        target=f["y"][:,:,J].astype(np.float32)
    mask=np.stack([single.OBS>t for t,_ in single.TRAIN])
    weights=(mask/(mask.sum(axis=1,keepdims=True)*len(mask))).astype(np.float32)
    return stages,target,weights


def fit(model):
    lock()
    data=source()
    chunk,loss=optimizer(model)
    for seed in SEEDS:
        path=OUT/f"fit_{model}_{seed}.npz"
        receipt=path.with_suffix(".json")
        if receipt.exists():
            info=repeat.read(receipt)
            assert info["fit"]==single.sha(path) and info["lock"]==single.sha(OUT/"lock.json")
            continue
        f=fixed(seed)
        results=[]
        losses=[]
        for name,theta in zip(prev.STARTS,starts(model,seed)):
            state=theta,jnp.zeros_like(theta),jnp.zeros_like(theta),jnp.array(0.,dtype=jnp.float32)
            for _ in range(UPDATES//CHUNK):
                state=chunk(state,f,*data)
            theta=np.asarray(state[0])
            assert int(state[-1])==UPDATES and np.isfinite(theta).all()
            results.append(theta)
            losses.append(float(loss(theta,f,*data)))
            print(model,seed,name,"source MSE",round(losses[-1],7),flush=True)
        assert np.isfinite(losses).all()
        np.savez_compressed(path,rates=np.stack(results))
        single.save_json(receipt,dict(utc=single.stamp(),lock=single.sha(OUT/"lock.json"),fit=single.sha(path),
                     seed=seed,starts=prev.STARTS,steps=UPDATES,source_losses=losses,chosen=int(np.argmin(losses)),
                     parameters=results[0].size))


def model_fit(model,seed):
    p=OUT/f"fit_{model}_{seed}.npz"
    info=repeat.read(p.with_suffix(".json"))
    assert info["fit"]==single.sha(p) and info["lock"]==single.sha(OUT/"lock.json")
    with np.load(p) as f:
        return f["rates"],info


def predict():
    lock()
    prev.parent_check()
    with np.load(repeat.OUT/"predictions.npz") as f:
        drivers=f["drivers"]
    arrays, receipts={},{}
    for model in MODELS:
        for seed in SEEDS:
            rates,info=model_fit(model,seed)
            key=f"{model}_{seed}"
            receipts[key]=single.sha(OUT/f"fit_{key}.json")
            for steps in (STEPS,2*STEPS):
                run,_=solver(model,steps)
                stages=drive_grid(drivers,steps)
                arrays[f"{key}_{steps}"]=np.stack([run(th,fixed(seed),stages) for th in rates])
    assert all(np.isfinite(v).all() for v in arrays.values())
    path=OUT/"predictions.npz"
    seal=OUT/"seal.json"
    if seal.exists():
        prior=repeat.read(seal)
        assert prior["fits"]==receipts and single.sha(path)==prior["predictions"]
        with np.load(path) as f:
            for k,v in arrays.items():
                np.testing.assert_allclose(v,f[k],rtol=1e-5,atol=3e-6)
        return
    np.savez_compressed(path,**arrays)
    single.save_json(seal,dict(utc=single.stamp(),fits=receipts,predictions=single.sha(path),
                               lock=single.sha(OUT/"lock.json"),drivers=prev.DESIGN["parent_forecasts"]))


def score():
    lock()
    prev.parent_check()
    seal=repeat.read(OUT/"seal.json")
    assert seal["lock"]==single.sha(OUT/"lock.json") and seal["predictions"]==single.sha(OUT/"predictions.npz")
    repeat.verify(repeat.read(repeat.OUT/"inputs.json"),repeat.RAW)
    with np.load(single.OUT/"training.npz") as f:
        scale=f["scales"][J]
    y=np.stack([repeat.measured(s,"RTN2","YFP_molecules",single.OBS) for s in repeat.SCHEDULES])/scale
    off=[repeat.last_off(s) for s in repeat.SCHEDULES]
    def metrics(pred,horizon=np.inf):
        return repeat.mse_by_schedule((pred-y)[:,:,None],off,horizon)[:,0]
    out={}
    with np.load(OUT/"predictions.npz") as f:
        for model in MODELS:
            meta=[model_fit(model,s)[1] for s in SEEDS]
            for s in SEEDS:
                assert seal["fits"][f"{model}_{s}"]==single.sha(OUT/f"fit_{model}_{s}.json")
            chosen=[m["chosen"] for m in meta]
            candidates=np.stack([f[f"{model}_{s}_{STEPS}"] for s in SEEDS])
            pred=candidates[np.arange(len(SEEDS)),chosen]
            ensemble=pred.mean(axis=0)
            per=metrics(ensemble)
            fine=np.mean([f[f"{model}_{s}_{2*STEPS}"][k] for s,k in zip(SEEDS,chosen)],axis=0)
            fine_mse=metrics(fine)
            out[model]=dict(primary=per.mean(),by_schedule=per.tolist(),half_step=fine_mse.mean(),
                            half_step_by_schedule=fine_mse.tolist(),first40=metrics(ensemble,40).mean(),
                            per_seed=[metrics(v).mean() for v in pred],
                            source_per_seed=[m["source_losses"][k] for m,k in zip(meta,chosen)],
                            starts={start:metrics(v).mean() for start,v in zip(prev.STARTS,candidates.mean(axis=0))})
    single.save_json(OUT/"scores.json",dict(utc=single.stamp(),seal=single.sha(OUT/"seal.json"),models=out,
                                           schedules=repeat.SCHEDULES,last_off=off))
    for k,v in out.items():
        print(k,round(v["primary"],6),np.round(v["by_schedule"],5))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["lock","fit","predict","score"])
    parser.add_argument("model",nargs="?",choices=MODELS)
    args=parser.parse_args()
    if args.action=="fit":
        fit(args.model)
    elif args.action=="lock":
        lock(True)
    else:
        {"predict":predict,"score":score}[args.action]()
