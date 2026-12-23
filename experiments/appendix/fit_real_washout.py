"""Train condition-exclusive single-input ODEs with nested stimulus validation."""
import sys
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from mixed_memory_data import digest,dump
from real_washout_data import D,OUT,LIG,TIME,columns,fold_seal,input_grid,lock,now,read,responses,source_ligands

SEEDS=[416,819]
STEPS=2400
CHUNK=100


def initial(model,n,seed):
    rng=np.random.default_rng(seed)
    normal=rng.normal
    if model=="latent_ode":
        k=n+12
        p=dict(rate=np.zeros(k),w=normal(0,1/np.sqrt(k),(k,24)),input=normal(0,.2,(1,24)),
               bias=normal(0,.12,24),output=normal(0,.035,(24,k)),direct=normal(0,.035,(1,k)))
    else:
        rates=np.array([.45,1.2,3.2])
        p=dict(rate=np.log(np.expm1(rates)),direct=normal(0,.015,(1,n)),mix=normal(0,.015,(3,n)),decay=np.zeros(n))
        if model!="current_gw":
            p.update(rate=np.log((rates-.05)/(14.-rates)),on=np.zeros(3))
        if model=="neural_rate_gw":
            p.update(input=normal(0,.85,(3,4)),bias=normal(0,.28,4),output=np.zeros((3,4)))
    return {k:jnp.asarray(v,dtype=jnp.float32) for k,v in p.items()}


@lru_cache(None)
def functions(model,n,dt=.1):
    _,unpack=ravel_pytree(initial(model,n,0))
    select=(TIME[1:]/dt).round().astype(int)-1
    def run(theta,u):
        p=unpack(theta)
        def field(s,raw):
            a=jnp.tanh(raw[:,None])
            if model=="latent_ode":
                h=jnp.tanh(s@p["w"]+a@p["input"]+p["bias"])-jnp.tanh(p["bias"])
                return -(.1+jax.nn.softplus(p["rate"]))*s+h@p["output"]+a@p["direct"]
            z,h,y=s[:,:3],s[:,3:6],s[:,6:]
            if model=="current_gw":
                rate=jax.nn.softplus(p["rate"])
            else:
                logit=p["rate"]+(raw[:,None]>.1)*p["on"]
                if model=="neural_rate_gw":
                    w=p["input"]
                    hidden=jnp.tanh(a[...,None]*w[0]+z[...,None]*w[1]+h[...,None]*w[2]+p["bias"])
                    logit=logit+(hidden*p["output"]).sum(axis=-1)
                rate=.05+13.95*jax.nn.sigmoid(logit)
            dy=-(.1+jax.nn.softplus(p["decay"]))*y+a@p["direct"]+h@p["mix"]
            return jnp.concatenate((rate*(a-z),rate*(z-h),dy),axis=1)
        def advance(s,inputs):
            mid=s+dt/2*field(s,inputs[:,0])
            s=s+dt*field(mid,inputs[:,1])
            return s,s[:,-n:]
        s=jnp.zeros((len(u),n+(12 if model=="latent_ode" else 6)),dtype=theta.dtype)
        _,series=jax.lax.scan(advance,s,u.swapaxes(0,1))
        return series[select].swapaxes(0,1)
    def loss(theta,u,target):
        return jnp.mean((run(theta,u)-target)**2)+1e-5*jnp.mean(theta**2)
    def chunk(carry,u,target):
        def update(_,state):
            theta,m,v,step=state
            g=jax.grad(loss)(theta,u,target)
            g*=jnp.minimum(1.,4./(jnp.linalg.norm(g)+1e-9))
            step+=1
            m=.9*m+.1*g
            v=.999*v+.001*g*g
            lr=.0008+.0082*(1+jnp.cos(jnp.pi*step/STEPS))/2
            theta=theta-lr*(m/(1-.9**step))/(jnp.sqrt(v/(1-.999**step))+1e-8)
            return theta,m,v,step
        return jax.lax.fori_loop(0,CHUNK,update,carry)
    return jax.jit(run),jax.jit(chunk)


def checkpoints(model,seed,ligands,genes,y,limit):
    folder=OUT/"fits"/model
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f"{'_'.join(ligands)}_{seed}_{limit}.npz"
    sig=dest.with_suffix(".json")
    protocol=digest(OUT/"lock.json")
    if dest.exists() and sig.exists():
        meta=read(sig)
        assert digest(dest)==meta["weights"] and meta["protocol"]==protocol and meta["rna"]==columns(ligands)
        with np.load(dest) as f:
            return f["parameters"]
    n=len(genes)
    u,scale=input_grid(ligands,ligands)
    # Averaging replicates removes only a parameter-independent term in squared error.
    target=y[:,:,:,1:].mean(axis=2).reshape(-1,6,n).astype("float32")
    theta,_=ravel_pytree(initial(model,n,seed))
    state=theta,jnp.zeros_like(theta),jnp.zeros_like(theta),jnp.array(0.,dtype=jnp.float32)
    _,chunk=functions(model,n)
    values=[np.asarray(theta)]
    for step in range(CHUNK,limit+1,CHUNK):
        state=chunk(state,u,target)
        values.append(np.asarray(state[0]))
    arr=np.stack(values)
    assert np.isfinite(arr).all()
    temp=dest.with_suffix(".partial.npz")
    np.savez_compressed(temp,parameters=arr)
    temp.replace(dest)
    dump(sig,dict(weights=digest(dest),protocol=protocol,rna=columns(ligands),peak=scale,limit=limit))
    return arr


def inner_scores(model,seed,inner,valid,gene_names,train_y,val_y):
    values=checkpoints(model,seed,[inner],gene_names,train_y,STEPS)
    u,_=input_grid([valid],[inner])
    run,_=functions(model,len(gene_names))
    # Genotype x replicate x time x gene. The 0.5 h RNA sample is exactly at washout.
    val=val_y[0,:,:,2:,:]
    return [float(np.mean((np.asarray(run(th,u))[:,None,1:,:]-val)**2)) for th in values]


def fit(held,model):
    lock()
    assert held in LIG and model in D["models"]
    if held!=LIG[0]:
        fold_seal(LIG[0])
    out=OUT/held
    out.mkdir(exist_ok=True)
    if (out/f"{model}.json").exists():
        assert digest(out/f"{model}.npz")==read(out/f"{model}.json")["predictions"]
        return
    sources=source_ligands(held)
    genes,y=responses(sources)
    rms=[]
    for inner in (0,1):
        rms.append([inner_scores(model,seed,sources[inner],sources[1-inner],genes,y[inner:inner+1],
                                 y[1-inner:2-inner]) for seed in SEEDS])
    curve=np.mean(rms,axis=(0,1))
    assert np.isfinite(curve).all()
    step=int(np.argmin(curve))*CHUNK
    u,peak=input_grid([held],sources)
    u_fine,_=input_grid([held],sources,.05)
    run=functions(model,len(genes))[0]
    fine=functions(model,len(genes),.05)[0]
    predictions=[]
    fine_predictions=[]
    for seed in SEEDS:
        th=checkpoints(model,seed,sources,genes,y,step)[-1]
        predictions.append(np.asarray(run(th,u)))
        fine_predictions.append(np.asarray(fine(th,u_fine)))
    yhat=np.mean(predictions,axis=0)
    refined=np.mean(fine_predictions,axis=0)
    assert np.isfinite(yhat).all() and np.isfinite(refined).all()
    dest=out/f"{model}.npz"
    np.savez_compressed(dest,pred=yhat,seeds=np.stack(predictions),fine=refined,genes=genes,
                        source_mean=y.mean(axis=(0,2))[:,1:,:])
    dump(out/f"{model}.json",dict(utc=now(),held=held,model=model,source_ligands=sources,rna_columns=columns(sources),
           inner_scores=rms,inner_order=sources,checkpoint=step,seeds=SEEDS,budget=STEPS,
           validation=float(curve.min()),n_targets=len(genes),n_parameters=len(th),emsa_scale=peak,
           refinement_rmse=float(np.sqrt(np.mean((yhat-refined)**2))),
           predictions=digest(dest),protocol=digest(OUT/"lock.json")))
    print("Frozen",held,model,"step",step,"CV MSE",round(float(curve.min()),5),flush=True)


if __name__=="__main__":
    for held in sys.argv[2:]:
        fit(held,sys.argv[1])
