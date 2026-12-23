"""Four matched-input dynamics classes; uses two-stage phase-state algebra.

Phase states here are signed deviations, not probability occupancies. All models
have named physical coordinates; auxiliary states do not receive interventions.
"""
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

TWIN = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(TWIN / "src"))
from nonmarkov.phase_type import phase_type_dynamics

jax.config.update('jax_enable_x64', True)
N = 6
MODELS = ['directed_memory', 'state_space', 'latent_ODE', 'neural_delay']


def shapes(model):
    if model == 'directed_memory':
        return {'decay':(N,), 'rate':(N,), 'A':(N,N), 'M1':(N,N), 'M2':(N,N), 'bias':(N,), 'initial':(2*N,)}
    if model == 'state_space':
        return {'decay':(3*N,), 'A':(3*N,3*N), 'bias':(3*N,), 'initial':(2*N,)}
    if model == 'latent_ODE':
        return {'decay':(3*N,), 'U':(3*N,24), 'b1':(24,), 'V':(24,3*N), 'b2':(3*N,), 'initial':(2*N,)}
    return {'decay':(N,), 'U':(4*N,24), 'b1':(24,), 'V':(24,N), 'b2':(N,), 'history':(N,)}


def unpack(theta, model):
    result={}; start=0
    for key, shape in shapes(model).items():
        size=int(np.prod(shape));result[key]=theta[start:start+size].reshape(shape);start+=size
    return result


def pack(values, model):
    return jnp.concatenate([jnp.ravel(values[k]) for k in shapes(model)])


def initialize(model, seed):
    rng=np.random.default_rng(seed); p={}
    for key,shape in shapes(model).items():
        if key=='decay':value=np.full(shape,np.log(np.expm1(.9)))
        elif key=='rate':value=np.full(shape,np.log(np.expm1(.85)))+rng.normal(0,.12,shape)
        elif key=='U':value=rng.normal(0,.2,shape)
        elif key in ['A','M1','M2','V']:value=rng.normal(0,.015,shape)
        else:value=np.zeros(shape)
        p[key]=jnp.array(value)
    return pack(p,model)


def physical_field(p, model, state, u, delayed=None):
    """state excludes the common observation-filter coordinates."""
    x=state[...,:N]; d=.1+jax.nn.softplus(p['decay'])
    if model=='directed_memory':
        lam=.15+jax.nn.softplus(p['rate']); occ=state[...,N:].reshape((-1,N,2))
        q=lam[:,None,None]*jnp.array([[-1.,1.],[0.,-1.]])[None]
        alpha=jnp.broadcast_to(jnp.array([1.,0.]),(N,2))
        # Phase-state dynamics, vectorized over sources and trajectories.
        by_source=jax.vmap(phase_type_dynamics,in_axes=(0,0,0,0))
        derivative,flux=jax.vmap(by_source,in_axes=(None,None,0,0))(q,alpha,occ,jnp.tanh(x))
        first_flux=occ[...,0]*lam[None]
        dx=-d*x+jnp.tanh(x)@p['A'].T+first_flux@p['M1'].T+flux@p['M2'].T+p['bias']+u
        return jnp.concatenate([dx,derivative.reshape((-1,2*N))],axis=-1)
    if model=='state_space':
        matrix=p['A']*(1-jnp.eye(3*N))-jnp.diag(d)
        f=state@matrix.T+p['bias']
    elif model=='latent_ODE':
        f=-d*state+jnp.tanh(state@p['U']+p['b1'])@p['V']+p['b2']
    else:
        inp=jnp.concatenate([x,delayed.reshape((-1,3*N))],axis=-1)
        return -d*x+jnp.tanh(inp@p['U']+p['b1'])@p['V']+p['b2']+u
    return f.at[...,:N].add(u)


def make_rollout(model, dt=.1, observation_stride=2, reset_memory=False):
    # Fixed delay coordinates at 0.5, 1.5, 3.0; integer-compatible refinements.
    lags=np.rint(np.array([.5,1.5,3.0])/dt).astype(int); length=int(lags.max())+2
    hidden=0 if model=='neural_delay' else 2*N; core=N+hidden
    def run(theta, inputs, clamps, values, sensor):
        p=unpack(theta,model); batch=inputs.shape[0]
        initial=jnp.zeros((batch,core+N))
        if hidden:initial=initial.at[:,N:core].set(p['initial'][None])
        hist=jnp.zeros((batch,length,N))
        if model=='neural_delay':hist=hist+p['history'][None,None]
        hist=hist.at[:,-1,:].set(0.)
        prev_mask=jnp.zeros((batch,N),dtype=bool)
        def step(carry, data):
            state,history,previous=carry; u,mask,value=data
            state=state.at[:,:N].set(jnp.where(mask,value,state[:,:N]))
            history=history.at[:,-1,:].set(state[:,:N])
            if reset_memory and model=='directed_memory':
                occ=state[:,N:core].reshape(batch,N,2)
                occ=jnp.where((mask&~previous)[...,None],0.,occ)
                state=state.at[:,N:core].set(occ.reshape(batch,2*N))
            def field(s,fraction):
                s=s.at[:,:N].set(jnp.where(mask,value,s[:,:N]))
                delayed=None
                if model=='neural_delay':
                    left=history[:,length-1-lags,:];right=history[:,length-lags,:]
                    delayed=left+(right-left)*fraction
                f=physical_field(p,model,s[:,:core],u,delayed)
                f=f.at[:,:N].set(jnp.where(mask,0.,f[:,:N]))
                observed_derivative=sensor[None]*(s[:,:N]-s[:,core:])
                return jnp.concatenate([f,observed_derivative],axis=-1)
            k1=field(state,0.);k2=field(state+dt*k1/2,.5);k3=field(state+dt*k2/2,.5);k4=field(state+dt*k3,1.)
            new=state+dt*(k1+2*k2+2*k3+k4)/6
            new=new.at[:,:N].set(jnp.where(mask,value,new[:,:N]))
            history=jnp.concatenate([history[:,1:,:],new[:,None,:N]],axis=1)
            obs=jnp.where(sensor[None]>0,new[:,core:],new[:,:N])
            return (new,history,mask),obs
        _,ys=jax.lax.scan(step,(initial,hist,prev_mask),
              (jnp.swapaxes(inputs,0,1),jnp.swapaxes(clamps,0,1),jnp.swapaxes(values,0,1)))
        return jnp.swapaxes(ys[observation_stride-1::observation_stride],0,1)
    return run


def without_memory(theta):
    p=unpack(theta,'directed_memory');p['M1']=jnp.zeros_like(p['M1']);p['M2']=jnp.zeros_like(p['M2'])
    return pack(p,'directed_memory')


def probe_inputs(dt=.1,horizon=8.,amplitude=.2):
    steps=int(round(horizon/dt)); pairs=[(i,j) for i in range(N) for j in range(N) if i!=j]
    U=np.zeros((2*len(pairs),steps,N)); C=np.ones_like(U,dtype=bool); V=np.zeros_like(U)
    for k,(i,j) in enumerate(pairs):
        C[2*k:2*k+2,:,j]=False;V[2*k+1,:,i]=amplitude
    return U,C,V,pairs


def make_training_chunk(model, total_updates=400):
    run=make_rollout(model)
    def objective(theta,U,C,V,sensor,Y,scale):
        pred=run(theta,U,C,V,sensor)
        return jnp.mean(((pred-Y)/scale[None,None])**2)+1e-4*jnp.mean(theta**2)
    vg=jax.value_and_grad(objective)
    def chunk(theta,first,second,step0,batches,U,C,V,sensor,Y,scale):
        def update(carry,idx):
            th,m,v,t=carry
            loss,grad=vg(th,U[idx],C[idx],V[idx],sensor,Y[idx],scale)
            finite=jnp.isfinite(loss)&jnp.all(jnp.isfinite(grad))
            grad=jnp.where(finite,grad,0.); norm=jnp.linalg.norm(grad);grad*=jnp.minimum(1.,5./(norm+1e-12))
            t=t+1;m=.9*m+.1*grad;v=.999*v+.001*grad*grad
            lr=.001+.009*.5*(1+jnp.cos(jnp.pi*jnp.minimum(t,total_updates)/total_updates))
            th=th-lr*(m/(1-.9**t))/(jnp.sqrt(v/(1-.999**t))+1e-8)
            return (th,m,v,t),jnp.array([loss,finite.astype(jnp.float64)])
        return jax.lax.scan(update,(theta,first,second,step0),batches)
    return jax.jit(chunk),jax.jit(run)
