"""Independent high-resolution simulator of edge-specific delays and a relaxation oscillator."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_ivp

from directed_memory_data import schedules
from mixed_memory_data import PAIRS, digest, dump, probes
from phase_history_data import features

OUT=Path(__file__).resolve().parents[1]/"results/stage3/multiscale_gw"
DESIGN=json.loads((OUT/"design.json").read_text())


def oscillator(t,z):
    x,y=z
    return .88*np.array([y,1.8*(1-x*x)*y-x])


def periodic_orbit():
    def crossing(t,z):
        return z[0]
    crossing.direction=1
    sol=solve_ivp(oscillator,(0,145),[2.,0.],method="DOP853",rtol=2e-11,atol=2e-12,
                  dense_output=True,events=crossing)
    t0,t1=sol.t_events[0][-2:]
    return lambda turns:sol.sol(t0+(t1-t0)*np.mod(turns,1)).T


def network(seed):
    rng=np.random.default_rng(seed)
    driven=rng.choice(6,2,replace=False)
    banned={tuple(driven),tuple(driven[::-1])}
    while True:
        active=rng.choice(6,3,replace=False)
        src=np.repeat(active,2)
        targets=rng.permutation(6)
        if all(i!=j and (i,j) not in banned for i,j in zip(src,targets)):
            break
    parent=np.empty(6,int)
    parent[targets]=src
    kinds=np.empty(6,int)
    kinds[targets]=[0,1,1,2,2,0] # two outputs per source with distinct kinetics
    unused=[(i,j) for i,j in PAIRS if i!=parent[j] and (i,j) not in banned]
    direct=np.zeros((6,6))
    for k in rng.choice(len(unused),3,replace=False):
        i,j=unused[k]
        direct[i,j]=rng.uniform(.17,.32)*rng.choice([-1,1])
    loading=np.zeros(6)
    loading[driven]=rng.uniform(.15,.22,2)*rng.choice([-1,1],2)
    return dict(parent=parent,kinds=kinds,direct=direct,loading=loading,decay=rng.uniform(1,1.3,6),
                fast=rng.uniform(3.2,4.5,6),slow=rng.uniform(.85,1.15,6),
                weight=rng.uniform(.26,.45,6)*rng.choice([-1,1],6))


def simulate(world,schedule,z0,dt=.025):
    u,c,v=schedule
    warm=40
    u,c,v=[np.concatenate([np.zeros((len(a),warm,6),dtype=a.dtype),a],axis=1) for a in (u,c,v)]
    state=np.zeros((len(u),44))
    state[:,-2:]=z0
    rate=np.stack([world["fast"],world["slow"]],axis=1)
    signs=np.stack([world["kinds"]!=1,np.select([world["kinds"]==1,world["kinds"]==2],[1.,-1.25])],axis=1)
    def field(s,force,mask,value):
        x=np.where(mask,value,s[:,:6])
        m=s[:,6:-2].reshape(-1,6,2,3)
        activated=np.tanh(x)
        filtered=(m[:,:,:,2]*signs).sum(axis=2)
        dx=-world["decay"]*x+activated@world["direct"]+filtered*world["weight"]+force+s[:,-2,None]*world["loading"]
        dm=np.empty_like(m)
        dm[:,:,:,0]=activated[:,world["parent"],None]-m[:,:,:,0]
        dm[:,:,:,1:]=m[:,:,:,:-1]-m[:,:,:,1:]
        dz=oscillator(0,s[:,-2:].T).T
        return np.column_stack([np.where(mask,0.,dx),(rate[None,:,:,None]*dm).reshape(len(s),-1),dz])
    out=[]
    for t in range(u.shape[1]):
        force,mask,value=u[:,t],c[:,t],v[:,t]
        state[:,:6]=np.where(mask,value,state[:,:6])
        for _ in range(round(.1/dt)):
            k1=field(state,force,mask,value)
            k2=field(state+dt*k1/2,force,mask,value)
            k3=field(state+dt*k2/2,force,mask,value)
            k4=field(state+dt*k3,force,mask,value)
            state+=dt*(k1+2*k2+2*k3+k4)/6
        if t%2==1:
            out.append(state[:,:6].copy())
    result=np.stack(out,axis=1)
    return result[:,:20],result[:,20:]


def generate():
    if (OUT/"data_freeze.json").exists():
        raise FileExistsError("Data already frozen")
    for folder in ("source","inputs","truth","fits","predictions"):
        (OUT/folder).mkdir(exist_ok=True)
    orbit=periodic_orbit()
    files=[OUT/"design.json",Path(__file__)]
    for seed in DESIGN["seeds"]:
        w=network(seed)
        rng=np.random.default_rng(seed+32400)
        source={}
        for split in ("train","validation","test"):
            inputs,families=schedules(split)
            phases=np.concatenate([rng.uniform()+.25*rng.permutation(4) for _ in families])
            z=orbit(phases)
            actions=tuple(np.repeat(a,4,axis=0) for a in inputs)
            h,treated=simulate(w,actions,z)
            zeros=tuple(np.zeros_like(a) for a in actions)
            hc,control=simulate(w,zeros,z)
            np.testing.assert_array_equal(h,hc)
            observed=h+rng.normal(0,.015,h.shape)
            yt=treated+rng.normal(0,.015,treated.shape)
            yc=control+rng.normal(0,.015,control.shape)
            arrays=dict(H=observed,U=actions[0],C=actions[1],V=actions[2])
            if split!="test":
                source.update({split+"_"+k:a for k,a in dict(arrays,Y=yt,Y0=yc).items()})
                continue
            file=OUT/"inputs"/f"{seed}.npz"
            np.savez_compressed(file,**arrays,families=np.repeat(families,4))
            files.append(file)
            probe=probes(True)
            oracle=np.stack([simulate(w,probe,np.repeat(zi[None],len(probe[0]),axis=0))[1] for zi in z[:4]])
            _,fine=simulate(w,tuple(a[:1] for a in actions),z[:1],dt=.0125)
            refine=float(np.max(abs(fine-treated[:1])))
            assert refine<2e-5, refine
            file=OUT/"truth"/f"{seed}.npz"
            np.savez_compressed(file,clean=treated,control=control,noisy=yt,noisy0=yc,oracle=oracle,
                                refinement=refine,z=z,**w)
            files.append(file)
        f=features(source["train_H"])
        source.update(center=f.mean(axis=0),spread=np.maximum(f.std(axis=0),.02),
                      scale=np.maximum(np.sqrt((source["train_Y"]**2).mean(axis=(0,1))),.05))
        file=OUT/"source"/f"{seed}.npz"
        np.savez_compressed(file,**source)
        files.append(file)
        print("Generated",seed,flush=True)
    dump(OUT/"data_freeze.json",{str(p.relative_to(OUT)) if p.is_relative_to(OUT) else str(p):digest(p) for p in files})


if __name__=="__main__":
    generate()

