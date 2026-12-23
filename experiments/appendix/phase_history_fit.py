"""History-conditioned forecasts of named interventions. Fitting reads only source arrays."""
import argparse
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

import directed_memory_models as original
from mixed_memory_data import digest, dump, probes
from phase_history_data import OUT, DESIGN, features

N=6
MEMORY="directed_memory"
ADAM_STEPS=600


def architecture(model):
    if model=="state_space":
        return model,12,0
    if model=="instant_driver":
        return "instant",0,2
    return MEMORY,12,int(model=="memory_driver")*2


def initialize(model, seed):
    kind,hidden,driver=architecture(model)
    rng=np.random.default_rng(530+seed)
    base=original.unpack(original.initialize("state_space" if kind=="state_space" else MEMORY,seed),
                         "state_space" if kind=="state_space" else MEMORY)
    if kind=="instant":
        base={k:base[k] for k in ("decay","A","bias")}
    else:
        del base["initial"]
    params={"base":base,"encoder":jnp.array(rng.normal(0,.015,(24,hidden+driver))),
            "offset":jnp.zeros(hidden+driver)}
    if driver or model=="memory_clock":
        params["raw_rates"]=jnp.log(jnp.expm1(jnp.array([.2,rng.uniform(.6,1.2)])))
        params["loadings"]=jnp.array(rng.normal(0,.03,(2 if driver else 6,N)))
    return params


def make_rollout(model,analytic=False):
    kind,hidden,driver=architecture(model)
    def rollout(p,initial_x,history_features,u,c,v):
        initial_hidden=history_features@p["encoder"]+p["offset"]
        initial=jnp.concatenate([initial_x,initial_hidden],axis=1)
        if driver or model=="memory_clock":
            damping,frequency=jax.nn.softplus(p["raw_rates"])
        if analytic:
            initial_driver=initial[:,-2:]
            initial=initial[:,:-2]
        def step(state,inputs):
            forcing,mask,value,time=inputs
            state=state.at[:,:N].set(jnp.where(mask,value,state[:,:N]))
            def field(s,t):
                x=jnp.where(mask,value,s[:,:N])
                if kind=="instant":
                    b=p["base"]
                    derivative=-(.1+jax.nn.softplus(b["decay"]))*x+jnp.tanh(x)@b["A"].T+b["bias"]+forcing
                else:
                    physical=s[:,:N+hidden].at[:,:N].set(x)
                    derivative=original.physical_field(p["base"],kind,physical,forcing)
                if driver:
                    if analytic:
                        co,si=jnp.cos(frequency*t),jnp.sin(frequency*t)
                        rotation=jnp.stack([jnp.stack([co,si]),jnp.stack([-si,co])])
                        z=jnp.exp(-damping*t)*(initial_driver@rotation)
                    else:
                        z=s[:,-2:]
                    derivative=derivative.at[:,:N].add(z@p["loadings"])
                    if not analytic:
                        dz=jnp.stack([-damping*z[:,0]-frequency*z[:,1],frequency*z[:,0]-damping*z[:,1]],axis=1)
                        derivative=jnp.concatenate([derivative,dz],axis=1)
                elif model=="memory_clock":
                    phase=frequency*t*jnp.arange(1,4)
                    basis=jnp.exp(-damping*t)*jnp.concatenate([jnp.cos(phase),jnp.sin(phase)])
                    derivative=derivative.at[:,:N].add(basis@p["loadings"])
                return derivative.at[:,:N].set(jnp.where(mask,0.,derivative[:,:N]))
            k1=field(state,time)
            k2=field(state+.05*k1,time+.05)
            k3=field(state+.05*k2,time+.05)
            k4=field(state+.1*k3,time+.1)
            state=state+.1*(k1+2*k2+2*k3+k4)/6
            state=state.at[:,:N].set(jnp.where(mask,value,state[:,:N]))
            return state,state[:,:N]
        inputs=tuple(jnp.swapaxes(a,0,1) for a in (u,c,v))+(.1*jnp.arange(u.shape[1]),)
        _,ys=jax.lax.scan(step,initial,inputs)
        return jnp.swapaxes(ys[1::2],0,1)
    return rollout


def compile_train(model):
    rollout=make_rollout(model)
    def objective(p,inputs,labels,scale):
        leaves=jax.tree.leaves(p)
        penalty=sum(jnp.sum(v**2) for v in leaves)/sum(v.size for v in leaves)
        return jnp.mean(((rollout(p,*inputs)-labels)/scale)**2)+1.e-4*penalty
    grad=jax.grad(objective)
    def chunk(carry,indices,inputs,labels,scale):
        def step(carry,idx):
            p,m,v,t=carry
            g=grad(p,tuple(a[idx] for a in inputs),labels[idx],scale)
            norm=jnp.sqrt(sum(jnp.sum(a**2) for a in jax.tree.leaves(g)))
            g=jax.tree.map(lambda a:a*jnp.minimum(1.,5./(norm+1.e-12)),g)
            t=t+1
            m=jax.tree.map(lambda old,a:.9*old+.1*a,m,g)
            v=jax.tree.map(lambda old,a:.999*old+.001*a**2,v,g)
            lr=.001+.009*.5*(1+jnp.cos(jnp.pi*t/ADAM_STEPS))
            p=jax.tree.map(lambda a,b,c:a-lr*(b/(1-.9**t))/(jnp.sqrt(c/(1-.999**t))+1.e-8),p,m,v)
            return (p,m,v,t),norm
        return jax.lax.scan(step,carry,indices)
    return jax.jit(chunk),jax.jit(rollout)


def prepare_inputs(history,schedules,source):
    return (history[:,-1],(features(history)-source["center"])/source["spread"],*schedules)


def fit_one(model,seed,chunk,run):
    with np.load(OUT/"source"/f"{seed}.npz") as src:
        def split(name):
            args=prepare_inputs(src[name+"_H"],[src[name+"_"+k] for k in ("U","C","V")],src)
            return tuple(map(jnp.asarray,args)),jnp.asarray(src[name+"_Y"])
        train,y=split("train")
        val,y_val=split("validation")
        scale=jnp.array(src["scale"])
    best=(float("inf"),None)
    history=[]
    for start in (0,1):
        key=seed*100+start
        p=initialize(model,key)
        zeros=jax.tree.map(jnp.zeros_like,p)
        carry=(p,zeros,zeros,jnp.array(0.))
        batches=np.random.default_rng(key+4567).integers(0,len(y),(ADAM_STEPS,8),dtype=np.int32)
        losses=[]
        for step in range(0,ADAM_STEPS+1,100):
            if step:
                carry,norm=chunk(carry,batches[step-100:step],train,y,scale)
                assert np.isfinite(np.asarray(norm)).all()
            loss=float(jnp.mean(((run(carry[0],*val)-y_val)/scale)**2))
            losses.append(loss)
            if loss<best[0]:
                best=(loss,carry[0],start,step)
        history.append(losses)
    destination=OUT/"fits"/f"{model}_{seed}.npz"
    params=dict(best[1])
    base=params.pop("base")
    np.savez_compressed(destination,**params,**{"base_"+k:v for k,v in base.items()})
    dump(destination.with_suffix(".json"),dict(validation=best[0],start=best[2],step=best[3],histories=history,
                                               parameters=sum(v.size for v in jax.tree.leaves(best[1]))))
    print("Fit",model,seed,round(best[0],5),flush=True)


def read_params(model,seed):
    with np.load(OUT/"fits"/f"{model}_{seed}.npz") as archive:
        params={k:archive[k] for k in archive if not k.startswith("base_")}
        params["base"]={k[5:]:archive[k] for k in archive if k.startswith("base_")}
    return params


def train():
    paths=[Path(__file__),Path(__file__).with_name("phase_history_data.py"),OUT/"design.json",OUT/"data_freeze.json",
           Path(original.__file__),Path(__file__).with_name("mixed_memory_data.py"),Path(__file__).with_name("directed_memory_data.py"),
           original.TWIN/"src/nonmarkov/phase_type.py"]
    hashes={str(path):digest(path) for path in paths}
    lock=OUT/"fit_inputs.json"
    if lock.exists():
        assert hashes==json.loads(lock.read_text())
    else:
        dump(lock,hashes)
    for model in DESIGN["models"]:
        chunk,run=compile_train(model)
        for seed in DESIGN["seeds"]:
            if not (OUT/"fits"/f"{model}_{seed}.json").exists():
                fit_one(model,seed,chunk,run)
    dump(OUT/"fit_freeze.json",{p.name:digest(p) for p in sorted((OUT/"fits").iterdir())})


def predict():
    for path,sha in json.loads((OUT/"fit_inputs.json").read_text()).items():
        assert digest(Path(path))==sha
    for name,sha in json.loads((OUT/"fit_freeze.json").read_text()).items():
        assert digest(OUT/"fits"/name)==sha
    for model in DESIGN["models"]:
        run=jax.jit(make_rollout(model))
        if model=="memory_driver":
            closed=jax.jit(make_rollout(model,analytic=True))
        for seed in DESIGN["seeds"]:
            p=read_params(model,seed)
            with np.load(OUT/"inputs"/f"{seed}.npz") as data,np.load(OUT/"source"/f"{seed}.npz") as source:
                observed=data["H"]
                sched=tuple(data[k] for k in ("U","C","V"))
                def forecast(h,s):
                    return np.asarray(run(p,*prepare_inputs(h,s,source)))
                wrong=np.roll(observed.reshape(-1,4,20,N),1,axis=1).reshape(observed.shape).copy()
                wrong[:,-1]=observed[:,-1]
                out=dict(forecast=forecast(observed,sched),control=forecast(observed,tuple(np.zeros_like(a) for a in sched)),
                         shuffled=forecast(wrong,sched))
                if model=="memory_driver":
                    out["analytic"]=np.asarray(closed(p,*prepare_inputs(observed,sched,source)))
                for name,release in (("step",False),("release",True)):
                    inputs=probes(release)
                    out[name]=np.stack([forecast(np.repeat(h[None],len(inputs[0]),axis=0),inputs) for h in observed[:4]])
            assert all(np.isfinite(a).all() for a in out.values())
            np.savez_compressed(OUT/"predictions"/f"{model}_{seed}.npz",**out)
        print("Predicted",model,flush=True)
    dump(OUT/"prediction_freeze.json",{p.name:digest(p) for p in sorted((OUT/"predictions").iterdir())})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["train","predict"])
    if parser.parse_args().action=="train":
        train()
    else:
        predict()

