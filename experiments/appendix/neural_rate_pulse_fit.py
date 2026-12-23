"""Four differentiable ODE fits on identical noisy training trajectories."""
import sys
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from mixed_memory_data import digest,dump
from neural_rate_pulse_data import D,OUT,STEPS,lock,now,pulses,read


def initialize(model,key):
    rng=np.random.default_rng(key)
    def rand(shape,scale):
        return rng.normal(0,scale,shape)
    if model=="latent_ode":
        p=dict(rate=np.zeros(18),w=rand((18,24),.18),input=rand((6,24),.2),
               bias=rand(24,.12),output=rand((24,18),.035),direct=rand((6,18),.035))
    else:
        rates=np.broadcast_to([.45,1.2,3.2],(6,3))
        p=dict(rate=np.log(np.expm1(rates)),decay=np.zeros(6),direct=rand((6,6),.015),
               mix=rand((18,6),.015))
        if model!="current_gw":
            p["rate"]=np.log((rates-.05)/(14.-rates))
            p["on"]=np.zeros((6,3))
        if model=="neural_rate_gw":
            p.update(input=rand((3,4),.85),bias=rand(4,.28),output=np.zeros((6,3,4)))
    return {k:jnp.asarray(v,dtype=jnp.float32) for k,v in p.items()}


@lru_cache(None)
def functions(model,substeps=2):
    _,unpack=ravel_pytree(initialize(model,0))
    width=18 if model=="latent_ode" else 42
    dt=.2/substeps

    def rollout(theta,raw):
        p=unpack(theta)
        def field(s,a):
            if model=="latent_ode":
                hidden=jnp.tanh(s@p["w"]+a@p["input"]+p["bias"])-jnp.tanh(p["bias"])
                return -(.1+jax.nn.softplus(p["rate"]))*s+hidden@p["output"]+a@p["direct"]
            z=s[:,:18].reshape(-1,6,3)
            h=s[:,18:36].reshape(-1,6,3)
            if model=="current_gw":
                rate=jax.nn.softplus(p["rate"])
            else:
                act=a[:,:,None]
                logits=p["rate"]+(act!=0)*p["on"]
                if model=="neural_rate_gw":
                    # The same named source drives its own rate at every stage.
                    w=p["input"]
                    hidden=jnp.tanh(act[...,None]*w[0]+z[...,None]*w[1]+h[...,None]*w[2]+p["bias"])
                    logits=logits+jnp.sum(hidden*p["output"],axis=-1)
                rate=.05+13.95*jax.nn.sigmoid(logits)
            dz=rate*(a[:,:,None]-z)
            dh=rate*(z-h)
            dy=-(.1+jax.nn.softplus(p["decay"]))*s[:,-6:]+a@p["direct"]+s[:,18:36]@p["mix"]
            return jnp.concatenate([dz.reshape(-1,18),dh.reshape(-1,18),dy],axis=1)
        def advance(s,a):
            def one(_,x):
                return x+dt*field(x+.5*dt*field(x,a),a)
            s=jax.lax.fori_loop(0,substeps,one,s)
            return s,s[:,-6:]
        initial=jnp.zeros((len(raw),width),dtype=theta.dtype)
        _,obs=jax.lax.scan(advance,initial,jnp.swapaxes(jnp.tanh(raw),0,1))
        return jnp.swapaxes(obs,0,1)

    def loss(theta,u,y,mask,scale):
        residual=(rollout(theta,u)-y)/scale
        return jnp.sum(residual**2*mask[:,:,None])/(6*jnp.sum(mask))

    def update(carry,indices,u,y,mask,scale):
        theta,m,v,k=carry
        def objective(p):
            return loss(p,u[indices],y[indices],mask[indices],scale)+1e-5*jnp.mean(p**2)
        g=jax.grad(objective)(theta)
        g*=jnp.minimum(1.,4./(jnp.linalg.norm(g)+1e-9))
        k=k+1
        m=.9*m+.1*g
        v=.999*v+.001*g**2
        lr=.0008+.0082*(1+jnp.cos(jnp.pi*k/D["optimization"]["steps"]))/2
        theta=theta-lr*(m/(1-.9**k))/(jnp.sqrt(v/(1-.999**k))+1e-8)
        return (theta,m,v,k),None

    def chunk(carry,indices,u,y,mask,scale):
        return jax.lax.scan(lambda state,ix:update(state,ix,u,y,mask,scale),carry,indices)[0]
    return jax.jit(rollout),jax.jit(loss),jax.jit(chunk)


def split_arrays(f,split):
    rows=f[split+"_rows"]
    mask=np.arange(STEPS)[None,:]<rows[:,0,None]+30
    return tuple(jnp.asarray(a,dtype=jnp.float32) for a in [pulses(rows),f[split+"_y"],mask,f["scale"]])


def fit_model(model):
    lock()
    freeze=read("training_freeze.json")
    folder=OUT/"fits"
    folder.mkdir(exist_ok=True)
    _,validation,chunk=functions(model)
    opt=D["optimization"]
    for seed in D["seeds"]:
        for regime in D["regimes"]:
            file=OUT/"training"/f"{seed}_{regime}.npz"
            assert freeze[file.name]==digest(file)
            dest=folder/f"{seed}_{regime}_{model}.npz"
            if dest.exists():
                continue
            with np.load(file) as f:
                train=split_arrays(f,"train")
                val=split_arrays(f,"validation")
            best=np.inf
            curves=[]
            for start in range(opt["starts"]):
                key=seed*100+start
                theta,_=ravel_pytree(initialize(model,key))
                state=(theta,jnp.zeros_like(theta),jnp.zeros_like(theta),jnp.array(0.,dtype=jnp.float32))
                order=np.random.default_rng(key+4567).integers(0,len(train[0]),(opt["steps"],opt["batch"]),dtype=np.int32)
                curve=[]
                for step in range(0,opt["steps"]+1,opt["checkpoint"]):
                    if step:
                        state=chunk(state,order[step-opt["checkpoint"]:step],*train)
                    value=float(validation(state[0],*val))
                    if not np.isfinite(value):
                        raise ArithmeticError((seed,regime,model,start,step))
                    curve.append(value)
                    if value<best:
                        best,point,choice=value,np.asarray(state[0]),(start,step)
                curves.append(curve)
            temp=dest.with_suffix(".partial.npz")
            np.savez_compressed(temp,theta=point,validation=best,choice=choice,curves=curves)
            temp.replace(dest)
            print("Fitted",model,seed,regime,choice,round(best,6),flush=True)


def seal():
    lock()
    files=[OUT/"fits"/f"{s}_{r}_{m}.npz" for s in D["seeds"] for r in D["regimes"] for m in D["models"]]
    hashes={p.name:digest(p) for p in files}
    if (OUT/"fit_freeze.json").exists():
        assert read("fit_freeze.json")["weights"]==hashes
    else:
        assert not (OUT/"test_scores.json").exists()
        dump(OUT/"fit_freeze.json",dict(frozen_utc=now(),weights=hashes,training=digest(OUT/"training_freeze.json"),
                                        protocol=digest(OUT/"lock.json")))


if __name__=="__main__":
    if sys.argv[1]=="seal":
        seal()
    else:
        assert sys.argv[1] in D["models"]
        fit_model(sys.argv[1])
