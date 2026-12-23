"""Paired forecast training and out-of-sample prediction, isolated from oracle arrays."""
import json
import sys
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

import directed_memory_models as core
import phase_history_fit as previous
from mixed_memory_data import digest, dump, probes
from multiscale_gw_data import OUT, DESIGN

RATES=np.array([.45,1.2,3.2])
PRIOR={"current_hybrid":"memory_driver","state_space":"state_space"}


def initialize(model,seed):
    if model in PRIOR:
        return previous.initialize(PRIOR[model],seed)
    rng=np.random.default_rng(925+seed)
    bank=model!="history_basis"
    hidden=36 if bank else 12
    p=previous.initialize("memory_driver",seed)["base"]
    if bank:
        p={k:p[k] for k in ("decay","A","bias")}
        p["mix"]=jnp.array(rng.normal(0,.015,(18,6)))
        if model=="learned_gw":
            p["raw_bank"]=jnp.array(np.tile(np.log(np.expm1(RATES)),(6,1)))
    # Same conditional time basis and initialization across all three fits.
    time_rng=np.random.default_rng(885+seed)
    return dict(base=p,encoder=jnp.array(rng.normal(0,.015,(24,hidden))),initial=jnp.zeros(hidden),
                time_in=jnp.array(time_rng.normal(0,.13,(24,20))),time_bias=jnp.zeros(20),
                coefficients=jnp.array(time_rng.normal(0,.13,(20,6))),phase_bias=jnp.zeros(6),
                time_mix=jnp.array(time_rng.normal(0,.05,(6,6))),raw_damp=jnp.array(-3.),
                raw_frequency=jnp.array(np.log(np.expm1(time_rng.uniform(.65,1.05)))))


def rollout_function(model):
    if model in PRIOR:
        return previous.make_rollout(PRIOR[model])
    bank=model!="history_basis"
    def rollout(p,x0,history,u,c,v):
        base=p["base"]
        state=jnp.concatenate([x0,history@p["encoder"]+p["initial"]],axis=-1)
        coeff=jnp.tanh(history@p["time_in"]+p["time_bias"])@p["coefficients"]+p["phase_bias"]
        omega=jax.nn.softplus(p["raw_frequency"])*jnp.arange(1,4)
        damping=jax.nn.softplus(p["raw_damp"])
        if bank:
            rate=jax.nn.softplus(base["raw_bank"]) if model=="learned_gw" else jnp.broadcast_to(jnp.array(RATES),(6,3))
            decay=.1+jax.nn.softplus(base["decay"])
        def step(s,args):
            external,mask,value,t=args
            s=s.at[:,:6].set(jnp.where(mask,value,s[:,:6]))
            def field(s,time):
                x=jnp.where(mask,value,s[:,:6])
                angle=time*omega
                basis=jnp.exp(-damping*time)*jnp.concatenate([jnp.cos(angle),jnp.sin(angle)])
                forcing=external+(coeff*basis)@p["time_mix"]
                if bank:
                    mem=s[:,6:].reshape(-1,6,3,2)
                    act=jnp.tanh(x)
                    dx=-decay*x+act@base["A"].T+mem[...,1].reshape(-1,18)@base["mix"]+base["bias"]+forcing
                    stage1=rate*(act[:,:,None]-mem[...,0])
                    stage2=rate*(mem[...,0]-mem[...,1])
                    ds=jnp.concatenate([dx,jnp.stack([stage1,stage2],axis=-1).reshape(-1,36)],axis=1)
                else:
                    ds=core.physical_field(base,"directed_memory",s.at[:,:6].set(x),forcing)
                return ds.at[:,:6].set(jnp.where(mask,0.,ds[:,:6]))
            k1=field(s,t)
            k2=field(s+.05*k1,t+.05)
            k3=field(s+.05*k2,t+.05)
            k4=field(s+.1*k3,t+.1)
            new=s+.1*(k1+2*k2+2*k3+k4)/6
            new=new.at[:,:6].set(jnp.where(mask,value,new[:,:6]))
            return new,new[:,:6]
        args=tuple(jnp.swapaxes(a,0,1) for a in (u,c,v))+(.1*jnp.arange(u.shape[1]),)
        _,states=jax.lax.scan(step,state,args)
        return jnp.swapaxes(states[1::2],0,1)
    return rollout


def paired_args(h,schedule,source):
    inputs=previous.prepare_inputs(h,schedule,source)
    return tuple(jnp.array(np.stack([a,a if k<2 else np.zeros_like(a)],axis=1)) for k,a in enumerate(inputs))


def compiled(model):
    _,unpack=ravel_pytree(initialize(model,123))
    forward=rollout_function(model)
    def paired(theta,inputs):
        flat=[a.reshape(-1,*a.shape[2:]) for a in inputs]
        trajectories=forward(unpack(theta),*flat)
        return trajectories.reshape(-1,2,*trajectories.shape[1:])
    def loss(theta,inputs,y,scale):
        err=(paired(theta,inputs)-y)/scale
        return .5*jnp.mean(err**2)+.5*jnp.mean((err[:,0]-err[:,1])**2)+1.e-4*jnp.mean(theta**2)
    grad=jax.grad(loss)
    def chunk(carry,batches,inputs,y,scale):
        def step(carry,idx):
            theta,m,v,t=carry
            g=grad(theta,tuple(a[idx] for a in inputs),y[idx],scale)
            norm=jnp.linalg.norm(g)
            g*=jnp.minimum(1.,5./(norm+1.e-12))
            t+=1
            m=.9*m+.1*g
            v=.999*v+.001*g**2
            lr=.001+.009*.5*(1+jnp.cos(jnp.pi*t/800))
            theta-=lr*(m/(1-.9**t))/(jnp.sqrt(v/(1-.999**t))+1.e-8)
            return (theta,m,v,t),norm
        return jax.lax.scan(step,carry,batches)
    return jax.jit(chunk),jax.jit(paired),jax.jit(lambda theta,*inputs:forward(unpack(theta),*inputs))


def fit(model,seed,chunk,paired):
    with np.load(OUT/"source"/f"{seed}.npz") as source:
        def split(name):
            sched=[source[f"{name}_{k}"] for k in ("U","C","V")]
            history=source[name+"_H"]
            labels=np.stack([source[name+"_Y"],source[name+"_Y0"]],axis=1)
            return paired_args(history,sched,source),jnp.array(labels),~np.any((sched[0]!=0)|sched[1],axis=1)
        train,yt,_=split("train")
        val,yv,unforced=split("validation")
        scale=jnp.array(source["scale"])
    mask=jnp.array(unforced[:,None,:])
    best_value=np.inf
    runs=[]
    for start in (0,1):
        key=seed*100+start
        theta,_=ravel_pytree(initialize(model,key))
        carry=(theta,jnp.zeros_like(theta),jnp.zeros_like(theta),jnp.array(0.))
        order=np.random.default_rng(key+4567).integers(0,len(yt),(800,6),dtype=np.int32)
        losses=[]
        for step in range(0,801,100):
            if step:
                carry,norm=chunk(carry,order[step-100:step],train,yt,scale)
                if not np.isfinite(np.asarray(norm)).all():
                    raise ArithmeticError((model,seed,start,step))
            err=(paired(carry[0],val)-yv)/scale
            value=float(jnp.sum(mask*(err[:,0]-err[:,1])**2)/(jnp.sum(mask)*yv.shape[2]))
            losses.append(value)
            if value<best_value:
                best_value,best_theta,best_start,best_step=value,np.asarray(carry[0]),start,step
        runs.append(losses)
    dest=OUT/"fits"/f"{model}_{seed}.npz"
    np.savez_compressed(dest,theta=best_theta)
    dump(dest.with_suffix(".json"),dict(parameters=len(best_theta),selected_start=best_start,selected_step=best_step,
                                         validation=best_value,runs=runs))
    print("Fit",model,seed,round(best_value,6),flush=True)


def source_hashes():
    files=[Path(__file__),Path(__file__).with_name("multiscale_gw_data.py"),Path(previous.__file__),
           Path(core.__file__),core.TWIN/"src/nonmarkov/phase_type.py",OUT/"design.json",OUT/"data_freeze.json"]
    return {str(p):digest(p) for p in files}


def train():
    lock=OUT/"fit_inputs.json"
    if lock.exists():
        assert json.loads(lock.read_text())==source_hashes()
    else:
        dump(lock,source_hashes())
    for model in DESIGN["models"]:
        chunk,paired,_=compiled(model)
        for seed in DESIGN["seeds"]:
            if not (OUT/"fits"/f"{model}_{seed}.json").exists():
                fit(model,seed,chunk,paired)
    dump(OUT/"fit_freeze.json",{p.name:digest(p) for p in (OUT/"fits").iterdir()})


def predict():
    assert json.loads((OUT/"fit_inputs.json").read_text())==source_hashes()
    for name,h in json.loads((OUT/"fit_freeze.json").read_text()).items():
        assert digest(OUT/"fits"/name)==h
    for model in DESIGN["models"]:
        _,paired,run=compiled(model)
        for seed in DESIGN["seeds"]:
            with np.load(OUT/"fits"/f"{model}_{seed}.npz") as params:
                theta=params["theta"]
            with np.load(OUT/"inputs"/f"{seed}.npz") as data,np.load(OUT/"source"/f"{seed}.npz") as src:
                observed=data["H"]
                future=np.asarray(paired(theta,paired_args(observed,[data[k] for k in ("U","C","V")],src)))
                actions=probes(True)
                after=np.stack([np.asarray(run(theta,*previous.prepare_inputs(np.repeat(h[None],60,axis=0),actions,src))) for h in observed[:4]])
            assert np.isfinite(future).all() and np.isfinite(after).all()
            np.savez_compressed(OUT/"predictions"/f"{model}_{seed}.npz",future=future,after=after)
        print("Predicted",model,flush=True)
    dump(OUT/"prediction_freeze.json",{p.name:digest(p) for p in (OUT/"predictions").iterdir()})


if __name__=="__main__":
    {"train":train,"predict":predict}[sys.argv[1]]()

