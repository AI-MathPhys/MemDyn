"""Fit dynamics on source schedules, then freeze forecasts and controlled probes."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import directed_memory_models as base
from mixed_memory_data import N, OUT, digest, dump, probes

DIRECT = "directed_memory"
HYBRID = "memory_driver"
DRIVER = "instant_driver"
INSTANT = "instant"


def initialize(model, seed):
    if model in base.MODELS:
        return base.initialize(model, seed)
    theta = base.initialize(DIRECT, seed)
    if model in (INSTANT, DRIVER):
        params = base.unpack(theta, DIRECT)
        theta = jnp.concatenate([params["decay"], params["A"].ravel(), params["bias"]])
    if model in (DRIVER, HYBRID):
        rng = np.random.default_rng(seed + 1341)
        # Initial values are shared across datasets and do not depend on truth.
        raw_rates = np.log(np.expm1([.2, .6 + rng.uniform(0, .6)]))
        theta = jnp.concatenate([theta, jnp.array(raw_rates), jnp.array(rng.normal(0, .03, 2*N))])
    return theta


def make_rollout(model, dt=.1):
    if model in base.MODELS:
        return base.make_rollout(model, dt=dt, observation_stride=round(.2/dt))
    memory = model == HYBRID
    driver = model in (DRIVER, HYBRID)
    core_size = 3*N if memory else N

    def rollout(theta, inputs, clamps, values, sensor):
        # The mixed experiment observes all physical nodes directly.
        if memory:
            params = base.unpack(theta[:138], DIRECT)
        else:
            decay = .1 + jax.nn.softplus(theta[:N])
            interaction = theta[N:N+N*N].reshape(N,N)
            intercept = theta[N+N*N:N+N*N+N]
        initial = jnp.zeros((inputs.shape[0], core_size + 2*int(driver)))
        if memory:
            initial = initial.at[:,N:core_size].set(params["initial"])
        if driver:
            damping, frequency = jax.nn.softplus(theta[-(2*N+2):-2*N])
            loadings = theta[-2*N:].reshape(2,N)
            initial = initial.at[:,core_size].set(1.)

        def step(state, schedule):
            input_value, mask, value = schedule
            state = state.at[:,:N].set(jnp.where(mask,value,state[:,:N]))

            def field(s):
                x = jnp.where(mask,value,s[:,:N])
                if memory:
                    physical = base.physical_field(params, DIRECT, s[:,:core_size].at[:,:N].set(x), input_value)
                else:
                    physical = -decay*x + jnp.tanh(x)@interaction.T + intercept + input_value
                if driver:
                    z = s[:,core_size:]
                    physical = physical.at[:,:N].add(z@loadings)
                    dz = jnp.stack([-damping*z[:,0] - frequency*z[:,1],
                                    frequency*z[:,0] - damping*z[:,1]], axis=1)
                    derivative = jnp.concatenate([physical,dz], axis=1)
                else:
                    derivative = physical
                return derivative.at[:,:N].set(jnp.where(mask,0.,derivative[:,:N]))

            k1 = field(state)
            k2 = field(state + dt*k1/2)
            k3 = field(state + dt*k2/2)
            k4 = field(state + dt*k3)
            new = state + dt*(k1+2*k2+2*k3+k4)/6
            new = new.at[:,:N].set(jnp.where(mask,value,new[:,:N]))
            return new, new[:,:N]

        grid = tuple(jnp.swapaxes(a,0,1) for a in (inputs,clamps,values))
        _, trajectory = jax.lax.scan(step,initial,grid)
        stride = round(.2/dt)
        return jnp.swapaxes(trajectory[stride-1::stride],0,1)
    return rollout


def train_functions(model):
    if model in base.MODELS:
        return base.make_training_chunk(model, total_updates=600)
    rollout = make_rollout(model)
    def loss(theta,u,c,v,sensor,y,scale):
        prediction = rollout(theta,u,c,v,sensor)
        return jnp.mean(((prediction-y)/scale)**2) + 1e-4*jnp.mean(theta**2)
    value_grad = jax.value_and_grad(loss)
    def chunk(theta, m, v, step, batches, u, c, values, sensor, y, scale):
        def update(carry, indices):
            theta, m, v, step = carry
            loss_value, grad = value_grad(theta,u[indices],c[indices],values[indices],sensor,y[indices],scale)
            finite = jnp.isfinite(loss_value) & jnp.all(jnp.isfinite(grad))
            grad = jnp.where(finite,grad,0.)
            grad *= jnp.minimum(1.,5./(jnp.linalg.norm(grad)+1e-12))
            step += 1
            m = .9*m + .1*grad
            v = .999*v + .001*grad**2
            rate = .001 + .009*.5*(1+jnp.cos(jnp.pi*step/600))
            theta -= rate*(m/(1-.9**step))/(jnp.sqrt(v/(1-.999**step))+1e-8)
            return (theta,m,v,step), jnp.array([loss_value,finite])
        return jax.lax.scan(update,(theta,m,v,step),batches)
    return jax.jit(chunk), jax.jit(rollout)


def fit(model, seed, chunk, run):
    with np.load(OUT / "train" / f"{seed}.npz") as archive:
        data = {key:jnp.array(archive[key]) for key in archive}
    def inputs(split):
        return tuple(data[f"{split}_{key}"] for key in ("U","C","V")) + (data["sensor"],)
    def validation(theta):
        return float(jnp.mean(((run(theta,*inputs("validation"))-data["validation_Y"])/data["scale"])**2))
    candidates = []
    log = []
    for start in (0,1):
        initial_seed = seed*100 + start
        theta = initialize(model,initial_seed)
        carry = (theta,jnp.zeros_like(theta),jnp.zeros_like(theta),jnp.array(0.))
        order = np.random.default_rng(initial_seed+4567).integers(0,len(data["train_U"]),(600,6),dtype=np.int32)
        best = (validation(theta),0,theta)
        checkpoints = [best[0]]
        for offset in range(0,600,100):
            carry, losses = chunk(*carry,order[offset:offset+100],*inputs("train"),data["train_Y"],data["scale"])
            if not np.asarray(losses[:,1]).all():
                raise ArithmeticError(f"Nonfinite update: {model} {seed} {start}")
            value = validation(carry[0])
            checkpoints.append(value)
            if value < best[0]:
                best = (value,offset+100,carry[0])
        candidates.append(best)
        log.append(dict(start=start,validation=checkpoints,selected_step=best[1]))
    index = int(np.argmin([v[0] for v in candidates]))
    path = OUT / "fits" / f"{model}_{seed}.npz"
    np.savez_compressed(path,selected=np.asarray(candidates[index][2]),alternative=np.asarray(candidates[1-index][2]))
    dump(path.with_suffix(".json"),dict(selected_start=index,validation=candidates[index][0],parameters=len(theta),histories=log))
    print("Fit",model,seed,"validation",round(candidates[index][0],6),flush=True)


def code_hashes():
    scripts = Path(__file__).resolve().parent
    files = [Path(__file__),scripts/"mixed_memory_data.py",scripts/"directed_memory_data.py",
             scripts/"directed_memory_models.py",base.TWIN/"src/nonmarkov/phase_type.py",OUT/"design.json",OUT/"data_freeze.json"]
    return {str(path):digest(path) for path in files}


def train(design):
    frozen = OUT / "implementation.json"
    if frozen.exists():
        assert json.loads(frozen.read_text()) == code_hashes()
    else:
        dump(frozen,code_hashes())
    for model in design["models"]:
        chunk, run = train_functions(model)
        for seed in design["seeds"]:
            if not (OUT / "fits" / f"{model}_{seed}.json").exists():
                fit(model,seed,chunk,run)
    dump(OUT/"fit_freeze.json",{p.name:digest(p) for p in sorted((OUT/"fits").iterdir())})


def predict(design):
    assert json.loads((OUT/"implementation.json").read_text()) == code_hashes()
    for name, value in json.loads((OUT/"fit_freeze.json").read_text()).items():
        assert digest(OUT/"fits"/name) == value
    for model in design["models"]:
        run = jax.jit(make_rollout(model))
        for seed in design["seeds"]:
            with np.load(OUT/"test_inputs"/f"{seed}.npz") as archive:
                heldout = tuple(archive[key] for key in ("U","C","V"))
            arrays = {}
            with np.load(OUT/"fits"/f"{model}_{seed}.npz") as params:
                for start in ("selected","alternative") if seed in design["seeds"][:2] else ("selected",):
                    for name, args in (("forecast",heldout),("step",probes(False)),("release",probes(True))):
                        prediction = np.asarray(run(params[start],*args,np.zeros(N)))
                        assert np.isfinite(prediction).all()
                        arrays[f"{start}_{name}"] = prediction
            np.savez_compressed(OUT/"predictions"/f"{model}_{seed}.npz",**arrays)
        print("Predicted",model,flush=True)
    dump(OUT/"prediction_freeze.json",{p.name:digest(p) for p in sorted((OUT/"predictions").glob("*.npz"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train","predict"])
    args = parser.parse_args()
    config = json.loads((OUT/"design.json").read_text())
    if args.step == "train":
        train(config)
    else:
        predict(config)

