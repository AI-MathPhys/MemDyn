"""Synthetic two-parent mixed kinetics, overlapping schedules and controlled shutoff probes."""
from itertools import combinations, permutations
from pathlib import Path
import json

import numpy as np
from scipy.linalg import expm

from directed_memory_data import make_schedule
from mixed_memory_data import digest, dump
from multiscale_gw_data import oscillator, periodic_orbit
from phase_history_data import features

OUT=Path(__file__).resolve().parents[1]/"results/stage3/two_parent_gw"
DESIGN=json.loads((OUT/"design.json").read_text())
PAIRS=list(combinations(range(6),2))
KINDS=("fast","slow","biphasic")


def network(seed):
    rng=np.random.default_rng(seed)
    driven=rng.choice(6,2,replace=False)
    banned={tuple(driven),tuple(driven[::-1])}
    while True:
        parents=np.stack([rng.permutation(6),rng.permutation(6)],axis=1)
        if np.any(parents[:,0]==parents[:,1]) or np.any(parents==np.arange(6)[:,None]):
            continue
        if not any((i,j) in banned for j,row in enumerate(parents) for i in row):
            break
    kinds=np.array([(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)])[rng.permutation(6)]
    for row in kinds:
        rng.shuffle(row)
    signs=rng.choice([-1,1],6)
    same=rng.permutation([1,1,1,-1,-1,-1])
    weight=rng.uniform(.25,.42,(6,2))*np.stack([signs,signs*same],axis=1)
    direct=np.zeros((6,6))
    unused=[(i,j) for j in range(6) for i in range(6) if i!=j and i not in parents[j] and (i,j) not in banned]
    for idx in rng.choice(len(unused),3,replace=False):
        i,j=unused[idx]
        direct[i,j]=rng.uniform(.17,.32)*rng.choice([-1,1])
    loading=np.zeros(6)
    loading[driven]=rng.uniform(.15,.22,2)*rng.choice([-1,1],2)
    return dict(parents=parents,kinds=kinds,weight=weight,direct=direct,loading=loading,
                decay=rng.uniform(1,1.3,6),fast=rng.uniform(3.2,4.5,(6,2)),slow=rng.uniform(.85,1.15,(6,2)))


def schedules(seed,split):
    rng=np.random.default_rng(seed+88240)
    withheld={tuple(sorted(p)) for p in rng.permutation(6).reshape(3,2)}
    schedules_out=[]; labels=[]
    for index,pair in enumerate(PAIRS):
        i,j=pair
        unseen=pair in withheld
        if split!="test" and unseen:
            continue
        sign=rng.choice([-1.,1.])
        if split=="train":
            variants=[("early",[(i,.6,3.,.85),(j,1.1,2.8,sign*.75)]),
                      ("late",[(j,.8,3.4,-.9),(i,1.6,3.7,sign*.65)])]
        elif split=="validation":
            variants=[("validation",[(j,1.2,3.1,.73),(i,1.5,3.5,-.8)])]
        else:
            variants=[("staggered",[(i,1.,5.,1.05),(j,1.9,5.6,-.95)]),
                      ("synchronous",[(i,.7,2.7,.95),(j,.7,2.7,.8),(i,5.1,7.1,-.8),(j,5.1,7.1,-1.)])]
        for family,pulses in variants:
            schedules_out.append(make_schedule(18 if split=="test" else 12,pulses))
            labels.append((i,j,family,unseen))
    return tuple(np.stack(group) for group in zip(*schedules_out)),labels


def probe_library():
    records=[]; schedules_out=[]
    for j in range(6):
        possible=[i for i in range(6) if i!=j]
        for protocol in ("sync","stagger"):
            arms=[(-1,-1)]+[(i,-1) for i in possible]
            if protocol=="stagger":
                arms += [(-1,i) for i in possible]
            arms+=list(combinations(possible,2) if protocol=="sync" else permutations(possible,2))
            for first,second in arms:
                u=np.zeros((84,6)); mask=np.ones_like(u,bool); v=np.zeros_like(u)
                mask[24:,j]=False
                if first!=-1:
                    v[:24,first]=.2
                if second!=-1:
                    v[8 if protocol=="stagger" else 0:24,second]=.2
                schedules_out.append((u,mask,v))
                records.append((j,protocol,first,second))
    return tuple(np.stack(group) for group in zip(*schedules_out)),records


def simulate(w,actions,z0,dt=.025):
    u,c,v=[np.concatenate([np.zeros((len(a),40,6),dtype=a.dtype),a],axis=1) for a in actions]
    state=np.zeros((len(u),80))
    state[:,-2:]=z0
    rate=np.stack([w["fast"],w["slow"]],axis=-1)
    signs=np.stack([w["kinds"]!=1,np.select([w["kinds"]==1,w["kinds"]==2],[1.,-1.25])],axis=-1)
    def field(s,ext,mask,value):
        x=np.where(mask,value,s[:,:6]); activated=np.tanh(x)
        mem=s[:,6:-2].reshape(-1,6,2,2,3)
        contributions=(mem[...,2]*signs).sum(axis=-1)*w["weight"]
        dx=-w["decay"]*x+activated@w["direct"]+contributions.sum(axis=-1)+ext+s[:,-2,None]*w["loading"]
        dm=np.empty_like(mem)
        dm[...,0]=activated[:,w["parents"]][...,None]-mem[...,0]
        dm[...,1:]=mem[...,:-1]-mem[...,1:]
        return np.column_stack([np.where(mask,0.,dx),(rate[...,None]*dm).reshape(len(s),-1),oscillator(0,s[:,-2:].T).T])
    observations=[]
    for t in range(u.shape[1]):
        args=(u[:,t],c[:,t],v[:,t])
        state[:,:6]=np.where(args[1],args[2],state[:,:6])
        for _ in range(round(.1/dt)):
            k1=field(state,*args); k2=field(state+.5*dt*k1,*args)
            k3=field(state+.5*dt*k2,*args); k4=field(state+dt*k3,*args)
            state+=dt*(k1+2*k2+2*k3+k4)/6
        if t%2:
            observations.append(state[:,:6].copy())
    series=np.stack(observations,axis=1)
    return series[:,:20],series[:,20:]


def exact_components(w):
    # Output in raw expression units. During the pulse the target is clamped.
    # At shutoff its differential state is zero and the two filters retain history.
    curves=np.zeros((6,6,2,30))
    for j in range(6):
        for slot,i in enumerate(w["parents"][j]):
            generator=np.zeros((7,7))
            for k,rate in enumerate((w["fast"][j,slot],w["slow"][j,slot])):
                off=3*k
                generator[off:off+3,off:off+3]=rate*(np.diag([-1.]*3)+np.diag([1.]*2,-1))
            kind=w["kinds"][j,slot]
            generator[6,2]=w["weight"][j,slot]*(kind!=1)
            generator[6,5]=w["weight"][j,slot]*(1. if kind==1 else (-1.25 if kind==2 else 0.))
            generator[6,6]=-w["decay"][j]
            step=expm(.2*generator)
            for role,duration in enumerate([2.4,1.6]):
                s=np.zeros(7)
                s[:6]=(np.eye(6)-expm(duration*generator[:6,:6]))@np.full(6,np.tanh(.2))
                for t in range(30):
                    s=step@s
                    curves[j,i,role,t]=s[6]
    return curves


def generate():
    if (OUT/"data_freeze.json").exists():
        raise FileExistsError("Already frozen")
    for folder in ("source","inputs","truth","fits","predictions"):
        (OUT/folder).mkdir(exist_ok=True)
    orbit=periodic_orbit(); files=[OUT/"design.json",Path(__file__)]
    checks=[]
    for seed in DESIGN["seeds"]:
        w=network(seed); rng=np.random.default_rng(seed+133400); src={}
        for split in ("train","validation","test"):
            actions,rows=schedules(seed,split)
            if split=="train":
                driven=actions[0]!=0
                overlap=np.sum(driven.sum(axis=-1)==2,axis=1)/np.sum(driven.any(axis=-1),axis=1)
                flat=actions[0].reshape(-1,6)
                corr=np.abs(np.corrcoef(flat.T)-np.eye(6))
                diag=dict(input_rank=int(np.linalg.matrix_rank(flat)),max_abs_source_corr=float(corr.max()),
                          overlap_min=float(overlap.min()),overlap_max=float(overlap.max()))
            phases=np.concatenate([rng.uniform()+.25*rng.permutation(4) for _ in rows])
            z=orbit(phases)
            batch=tuple(np.repeat(a,4,axis=0) for a in actions)
            h,treated=simulate(w,batch,z)
            hc,control=simulate(w,tuple(np.zeros_like(a) for a in batch),z)
            np.testing.assert_array_equal(h,hc)
            observed=h+rng.normal(0,.015,h.shape)
            yt=treated+rng.normal(0,.015,treated.shape)
            yc=control+rng.normal(0,.015,control.shape)
            arrays=dict(H=observed,U=batch[0],C=batch[1],V=batch[2])
            if split!="test":
                src.update({split+"_"+k:a for k,a in dict(arrays,Y=yt,Y0=yc).items()})
                continue
            file=OUT/"inputs"/f"{seed}.npz"
            np.savez_compressed(file,**arrays,pairs=np.repeat([row[:2] for row in rows],4,axis=0),
                                families=np.repeat([r[2] for r in rows],4),unseen=np.repeat([r[3] for r in rows],4))
            files.append(file)
            curves=exact_components(w)
            probes,records=probe_library()
            keep=[k for k,(j,_,a,b) in enumerate(records) if (a==-1 or a in w["parents"][j]) and (b==-1 or b in w["parents"][j])]
            chosen=[records[k] for k in keep]
            _,direct=simulate(w,tuple(a[keep] for a in probes),np.repeat(z[:1],len(keep),axis=0))
            discrepancies=[]
            for k,(j,protocol,a,b) in enumerate(chosen):
                actual=direct[k,12:,j]-direct[chosen.index((j,protocol,-1,-1)),12:,j]
                expected=np.zeros(30)
                if a!=-1: expected+=curves[j,a,0]
                if b!=-1: expected+=curves[j,b,int(protocol=="stagger")]
                discrepancies.append(float(np.max(np.abs(actual-expected))))
            _,fine=simulate(w,tuple(a[:1] for a in batch),z[:1],dt=.0125)
            diag.update(seed=seed,probe_error=max(discrepancies),refinement=float(np.max(np.abs(fine-treated[:1]))))
            assert diag["probe_error"]<2e-6 and diag["refinement"]<2e-5 and diag["input_rank"]==6,diag
            file=OUT/"truth"/f"{seed}.npz"
            np.savez_compressed(file,clean=treated,control=control,noisy=yt,noisy0=yc,curves=curves,**w)
            files.append(file)
        f=features(src["train_H"])
        src.update(center=f.mean(axis=0),spread=np.maximum(f.std(axis=0),.02),
                   scale=np.maximum(np.sqrt((src["train_Y"]**2).mean(axis=(0,1))),.05))
        file=OUT/"source"/f"{seed}.npz"
        np.savez_compressed(file,**src); files.append(file); checks.append(diag)
        print("Prepared",seed,flush=True)
    dump(OUT/"generator_checks.json",checks); files.append(OUT/"generator_checks.json")
    dump(OUT/"data_freeze.json",{str(p.relative_to(OUT)) if p.is_relative_to(OUT) else str(p):digest(p) for p in files})


if __name__=="__main__":
    generate()

