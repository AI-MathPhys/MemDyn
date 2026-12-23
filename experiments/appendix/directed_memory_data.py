"""Independent SciPy data generator, isolated from fitting/selection."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from scipy.integrate import solve_ivp

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/stage3/directed_memory_pilot'
N=6
CASES=['markov','hidden_mediators','measurement_filter','hidden_common_cause']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_schedule(horizon, pulses=(), clamps=(), dt=.1):
    steps=int(round(horizon/dt));u=np.zeros((steps,N));c=np.zeros((steps,N),bool);v=np.zeros((steps,N))
    for node,start,end,amp in pulses:u[int(round(start/dt)):int(round(end/dt)),node]+=amp
    for node,start,end,amp in clamps:
        c[int(round(start/dt)):int(round(end/dt)),node]=True;v[int(round(start/dt)):int(round(end/dt)),node]=amp
    return u,c,v


def schedules(split):
    records=[];families=[]
    if split=='train':
        for i in range(N):
            for sign in [-1,1]:records.append(make_schedule(12,[(i,1,2 if sign<0 else 3,.8*sign)]));families.append('single')
        for i in range(N):
            records.append(make_schedule(12,[(i,.8,2.8,.8),((i+1)%N,2.2,3.2,-.8)]));families.append('pair')
    elif split=='validation':
        for i in range(N):
            pulses=[(i,.6,2.1,.7 if i%2==0 else -.9)]
            if i%2:pulses.append(((i+1)%N,3.2,4.7,.7))
            records.append(make_schedule(12,pulses));families.append('validation')
    else:
        for i in range(4):records.append(make_schedule(18,[(i,1,5,1.2 if i%2==0 else -1.)]));families.append('long')
        for i in range(4):records.append(make_schedule(18,[(i,.6,2.6,.9),(i,5,7,-.9)]));families.append('repeated')
        for i in range(2):records.append(make_schedule(18,[(i,1,3,1.),(i+3,2,4,-1.)]));families.append('new_pair')
        for i in [2,4]:records.append(make_schedule(18,[(i,.5,2,.8)],[(i,2,4,0.)]));families.append('pulse_then_clamp')
    return tuple(np.stack([r[k] for r in records]) for k in range(3)),families


def parameters(seed,case):
    rng=np.random.default_rng(seed)
    candidates=[(j,i) for j in range(N) for i in range(N) if i!=j and (i,j) not in [(4,5),(5,4)]]
    selected=rng.choice(len(candidates),9,replace=False);a=np.zeros((N,N))
    for k in selected:
        j,i=candidates[k];a[j,i]=rng.choice([-1,1])*rng.uniform(.25,.55)
    a*=np.minimum(1.,.65/np.maximum(np.sum(abs(a),axis=1),1e-12))[:,None]
    direct=a.copy();memory=np.zeros_like(a)
    if case=='hidden_mediators':
        for k in selected[:5]:
            j,i=candidates[k];memory[j,i]=direct[j,i];direct[j,i]=0.
    return dict(case=case,seed=seed,A=direct.tolist(),M=memory.tolist(),adjacency=(a!=0).astype(int).tolist(),
        decay=rng.uniform(1.,1.3,N).tolist(),rate=rng.uniform(.7,1.5,N).tolist(),
        sensor=(rng.uniform(.6,1.2,N) if case=='measurement_filter' else np.zeros(N)).tolist(),
        cause_loading=[0.,0.,0.,0.,.45,.55],cause_initial=[.6,0.])


def reference(p,U,C,V,dt=.1,observation_dt=.2):
    A=np.array(p['A']);M=np.array(p['M']);d=np.array(p['decay']);rate=np.array(p['rate']);sensor=np.array(p['sensor'])
    loading=np.array(p['cause_loading']); case=p['case']; horizon=len(U)*dt
    state=np.zeros(4*N+2);state[3*N:3*N+2]=p['cause_initial']
    times=np.arange(1,int(round(horizon/observation_dt))+1)*observation_dt
    output=np.zeros((len(times),N));records=np.c_[U,C.astype(float),V]
    changes=np.r_[0,np.flatnonzero(np.any(records[1:]!=records[:-1],axis=1))+1,len(U)]
    for left,right in zip(changes[:-1],changes[1:]):
        u,mask,value=U[left],C[left],V[left];state[:N]=np.where(mask,value,state[:N])
        def field(t,s):
            x=np.where(mask,value,s[:N]);h=s[N:3*N].reshape(N,2);cause=s[3*N:3*N+2];obs=s[3*N+2:]
            dx=-d*x+A@np.tanh(x)+M@h[:,1]+u
            if case=='hidden_common_cause':dx+=loading*cause[0]
            dx=np.where(mask,0.,dx)
            dh=np.c_[rate*(np.tanh(x)-h[:,0]),rate*(h[:,0]-h[:,1])]
            dc=np.array([-.08*cause[0]-.9*cause[1],.9*cause[0]-.08*cause[1]])
            return np.r_[dx,dh.ravel(),dc,sensor*(x-obs)]
        start,end=left*dt,right*dt
        sol=solve_ivp(field,(start,end),state,method='DOP853',rtol=2e-10,atol=2e-12,dense_output=True)
        assert sol.success
        ix=np.flatnonzero((times>start+1e-10)&(times<=end+1e-10));states=sol.sol(times[ix]).T
        output[ix]=states[:,3*N+2:] if case=='measurement_filter' else states[:,:N]
        state=sol.y[:,-1]
    return output


def prepare():
    assert not (OUT/'data_freeze.json').exists(),'Data already frozen'
    design=json.loads((OUT/'design_lock.json').read_text())
    for path,h in design['provenance'].items():assert sha(path)==h
    for folder in ['training','test_inputs','sealed','models','predictions']:(OUT/folder).mkdir(exist_ok=True)
    manifest=[]; files=['design_lock.json']
    for seed in design['population']['network_seeds']:
        for ci,case in enumerate(CASES):
            name=f'{case}_{seed}';p=parameters(seed,case);rng=np.random.default_rng(seed+10000*ci)
            datasets={}
            for split in ['train','validation','test']:
                (U,C,V),families=schedules(split)
                clean=np.stack([reference(p,u,c,v) for u,c,v in zip(U,C,V)])
                noisy=np.repeat(clean,2,axis=0)+rng.normal(0,.015,(len(clean)*2,*clean.shape[1:]))
                datasets[split]=dict(U=np.repeat(U,2,axis=0),C=np.repeat(C,2,axis=0),V=np.repeat(V,2,axis=0),Y=noisy,
                    clean=clean,inputs=(U,C,V),families=families)
            scale=np.maximum(np.sqrt(np.mean(datasets['train']['Y']**2,axis=(0,1))),.05)
            trainfile=f'training/{name}.npz';inputsfile=f'test_inputs/{name}.npz';sealedfile=f'sealed/{name}.npz';pfile=f'sealed/{name}_parameters.json'
            data={f'{s}_{k}':datasets[s][k] for s in ['train','validation'] for k in ['U','C','V','Y']}
            np.savez_compressed(OUT/trainfile,**data,scale=scale,sensor=np.array(p['sensor']))
            U,C,V=datasets['test']['inputs'];np.savez_compressed(OUT/inputsfile,U=U,C=C,V=V)
            np.savez_compressed(OUT/sealedfile,clean=datasets['test']['clean'],noisy=datasets['test']['Y'],
                adjacency=np.array(p['adjacency']).T,sensor=np.array(p['sensor']),scale=scale)
            (OUT/pfile).write_text(json.dumps(p,indent=2))
            manifest.append(dict(name=name,case=case,seed=seed,training=trainfile,test_inputs=inputsfile,sealed=sealedfile,
                                 parameters=pfile,families=datasets['test']['families']))
            files += [trainfile,inputsfile,sealedfile,pfile]
            print('Prepared',name,flush=True)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2));files.append('manifest.json')
    freeze=dict(frozen_unix=time.time(),files={f:sha(OUT/f) for f in files},code_sha256=sha(__file__))
    (OUT/'data_freeze.json').write_text(json.dumps(freeze,indent=2));print('Data frozen')


if __name__=='__main__':prepare()
