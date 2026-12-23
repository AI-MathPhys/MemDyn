"""Calibrate time-invariant filters on source pulses with neural-rate readouts frozen."""
import argparse
import itertools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import least_squares

import fit_real_washout as ode
import msn2_pulse_data as single
import msn2_repeated_pulses as repeat
from fit_msn2_pulse import DT

OUT = repeat.OUT.parent / "msn2_rtn2_constant_rates"
DESIGN = repeat.read(OUT / "design.json")
N = len(single.GENES)
J = single.GENES.index(DESIGN["target"])
SEEDS = repeat.SEEDS
MODES = ("rtn2_recovery", "rtn2_full", "panel_full")
NEURAL = "neural_rate_gw"
FROZEN = single.OUT / f"final_{NEURAL}.npz"
LOW, HIGH = .05, 14.

# Source optimization uses doubles. The stored neural parameters retain their original values.
jax.config.update("jax_enable_x64", True)
ode.TIME = np.r_[0.,single.OBS/60]


def source_lock():
    repeat.lock()
    return dict(design=single.sha(OUT/"design.json"), implementation=single.sha(Path(__file__)),
                weights=single.sha(FROZEN), single_pulses=single.sha(single.OUT/"training.npz"),
                prior_lock=single.sha(single.OUT/"lock.json"))


def check_parent():
    seal = repeat.read(repeat.OUT/"prediction_seal.json")
    assert seal["predictions"] == DESIGN["parent_forecasts"] == single.sha(repeat.OUT/"predictions.npz")
    assert seal["raw"] == single.sha(repeat.OUT/"inputs.json")
    assert seal["lock"] == single.sha(repeat.OUT/"lock.json")


def frozen(seed):
    with np.load(FROZEN) as f:
        theta = f[f"weights_{seed}"]
    _, unpack = ravel_pytree(ode.initial(NEURAL,N,seed))
    return theta, unpack(theta)


def constant_params(p, rates):
    # Use the archived constant-rate solver. Its rate parameter is inverse softplus.
    independent = {k:jnp.asarray(p[k],jnp.float64) for k in ("direct","mix","decay")}
    independent["rate"] = jnp.log(jnp.expm1(rates))
    return ravel_pytree(independent)[0]


def source_residual(pred, y, mask, mode):
    if mode == "rtn2_recovery":
        e = (pred[:,:,J]-y[:,:,J])*mask
        return (e / jnp.sqrt(mask.sum(axis=1,keepdims=True))).ravel() / np.sqrt(len(single.TRAIN))
    err = pred-y if mode == "panel_full" else pred[:,:,J]-y[:,:,J]
    return err.ravel()/np.sqrt(err.size)


def estimate(p, inputs, y, mask, mode):
    run,_ = ode.functions("current_gw",N,DT)
    # Pass data as arguments so both seeds and all starts use the same numerical operations.
    def residual(log_rate):
        prediction = run(constant_params(p,jnp.exp(log_rate)),inputs)
        return source_residual(prediction,y,mask,mode)
    fun = jax.jit(residual)
    jac = jax.jit(jax.jacfwd(residual))
    seeds = list(itertools.product([.25,8.],repeat=3)) + [(.45,1.2,3.2),(3.,3.,3.),(12.,1.,.1)]
    fits = []
    for start in seeds:
        opt = least_squares(lambda x:np.asarray(fun(x)),np.log(start),
                            jac=lambda x:np.asarray(jac(x)),bounds=np.log([LOW,HIGH]),
                            ftol=1e-11,xtol=1e-10,gtol=1e-10,max_nfev=250)
        assert opt.success and np.isfinite(opt.cost),opt.message
        fits.append((2*float(opt.cost),np.exp(opt.x)))
    best, rates = min(fits,key=lambda f:f[0])
    return rates, dict(objective=best, rates_per_h=rates.tolist(), start_objectives=[f[0] for f in fits])


def calibrate():
    spec = source_lock()
    path = OUT/"calibration.json"
    if path.exists():
        assert repeat.read(path)["lock"] == spec
        return
    with np.load(single.OUT/"training.npz") as f:
        np.testing.assert_array_equal(f["train"],single.TRAIN)
        np.testing.assert_array_equal(f["promoters"],single.GENES)
        assert len(single.TRAIN)==16 and single.HELD not in single.TRAIN
        inputs = single.inputs(f["tf"][:len(single.TRAIN)],DT).astype(float)
        y = f["y"]
    mask = np.asarray([single.OBS>duration for duration,_ in single.TRAIN])
    fits = {}
    for seed in SEEDS:
        theta,p = frozen(seed)
        run,_=ode.functions(NEURAL,N,DT)
        adaptive=np.asarray(run(theta,inputs.astype(np.float32)))
        rows = {"adaptive_source_recovery": float(np.sum(source_residual(adaptive,y,mask,"rtn2_recovery")**2))}
        for mode in MODES:
            rates, rec = estimate(p,inputs,y,mask,mode)
            const,_=ode.functions("current_gw",N,DT)
            yh=np.asarray(const(constant_params(p,rates),inputs))
            rec["source_recovery"]=float(np.sum(source_residual(yh,y,mask,"rtn2_recovery")**2))
            rows[mode]=rec
            print(seed,mode,np.round(rates,4),round(rec["objective"],6),flush=True)
        fits[str(seed)]=rows
    single.save_json(path,dict(utc=single.stamp(),lock=spec,source_schedules=single.TRAIN,estimates=fits))


def simulate_numpy(p, rates, drivers, dt):
    """Independent midpoint simulation for fixed rates and continuously carried states."""
    u=single.inputs(drivers,dt).astype(float)
    z=np.zeros((len(u),3))
    h=z.copy()
    y=np.zeros((len(u),N))
    direct,mix,decay=(np.asarray(p[k],dtype=float) for k in ("direct","mix","decay"))
    decay=.1+np.logaddexp(0.,decay)
    out=[]
    for start,mid in u.transpose(1,2,0):
        a=np.tanh(start[:,None])
        zm=z+dt/2*rates*(a-z)
        hm=h+dt/2*rates*(z-h)
        ym=y+dt/2*(a@direct+h@mix-decay*y)
        am=np.tanh(mid[:,None])
        z+=dt*rates*(am-zm)
        h+=dt*rates*(zm-hm)
        y+=dt*(am@direct+hm@mix-decay*ym)
        out.append(y.copy())
    indices=np.rint(single.OBS/(60*dt)).astype(int)-1
    return np.stack(out,axis=1)[:,indices]


def predict():
    spec=source_lock()
    check_parent()
    cal=repeat.read(OUT/"calibration.json")
    assert cal["lock"]==spec
    path=OUT/"predictions.npz"
    seal_path=OUT/"seal.json"
    if seal_path.exists():
        seal=repeat.read(seal_path)
        assert seal["calibration"]==single.sha(OUT/"calibration.json") and seal["predictions"]==single.sha(path)
        return
    with np.load(repeat.OUT/"predictions.npz") as f:
        drivers=f["drivers"]
        reference=f[NEURAL+"_seeds"]
    out={}
    worst=0.
    for k,seed in enumerate(SEEDS):
        theta,p=frozen(seed)
        adaptive,_=ode.functions(NEURAL,N,DT)
        replay=np.asarray(adaptive(theta,single.inputs(drivers,DT)))
        np.testing.assert_allclose(replay,reference[k],rtol=1e-5,atol=2e-6)
        for mode in MODES:
            rates=np.array(cal["estimates"][str(seed)][mode]["rates_per_h"])
            for dt,suffix in [(DT,""),(DT/2,"_fine")]:
                run,_=ode.functions("current_gw",N,dt)
                pred=np.asarray(run(constant_params(p,rates),single.inputs(drivers,dt).astype(float)))
                audit=simulate_numpy(p,rates,drivers,dt)
                worst=max(worst,float(np.max(np.abs(pred-audit))))
                np.testing.assert_allclose(pred,audit,rtol=1e-9,atol=1e-10)
                out[f"{mode}_{seed}{suffix}"]=pred
    np.savez_compressed(path,**out)
    single.save_json(seal_path,dict(utc=single.stamp(),calibration=single.sha(OUT/"calibration.json"),
        parent=DESIGN["parent_forecasts"],predictions=single.sha(path),numpy_max_abs=worst))


def score():
    source_lock()
    check_parent()
    seal=repeat.read(OUT/"seal.json")
    assert seal["predictions"]==single.sha(OUT/"predictions.npz") and seal["calibration"]==single.sha(OUT/"calibration.json")
    repeat.verify(repeat.read(repeat.OUT/"inputs.json"),repeat.RAW)
    with np.load(single.OUT/"training.npz") as f:
        scale=f["scales"][J]
    truth=np.stack([repeat.measured(s,"RTN2","YFP_molecules",single.OBS) for s in repeat.SCHEDULES])/scale
    ends=[repeat.last_off(s) for s in repeat.SCHEDULES]
    def metrics(pred,horizon=np.inf):
        return repeat.mse_by_schedule((pred-truth)[:,:,None],ends,horizon)[:,0]
    result={}
    with np.load(repeat.OUT/"predictions.npz") as old,np.load(OUT/"predictions.npz") as new:
        for model in [NEURAL,*MODES,"latent_ode","two_rate_gw","source_mean"]:
            if model in MODES:
                seeds=np.stack([new[f"{model}_{seed}"][:,: ,J] for seed in SEEDS])
                pred=seeds.mean(axis=0)
                fine=np.mean([new[f"{model}_{seed}_fine"][:,:,J] for seed in SEEDS],axis=0)
            else:
                pred=old[model][:,:,J]
                seeds=old[model+"_seeds"][:,:,:,J] if model+"_seeds" in old else []
                fine=old[model+"_fine"][:,:,J] if model+"_fine" in old else pred
            per=metrics(pred)
            rec=dict(primary=per.mean(),by_schedule=per.tolist(),first40=metrics(pred,40).mean(),
                     half_step=metrics(fine).mean(),by_seed=[metrics(v).mean() for v in seeds])
            result[model]=rec
    previous=repeat.read(repeat.OUT/"scores.json")["models"]
    for model in [NEURAL,"latent_ode","two_rate_gw","source_mean"]:
        np.testing.assert_allclose(result[model]["primary"],previous[model]["by_promoter"]["RTN2"],atol=2e-7)
    single.save_json(OUT/"scores.json",dict(utc=single.stamp(),seal=single.sha(OUT/"seal.json"),
            schedules=repeat.SCHEDULES,off_min=ends,models=result))
    for k,v in result.items():
        print(k,round(v["primary"],6),np.round(v["by_schedule"],4))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["calibrate","predict","score"])
    action=parser.parse_args().action
    {"calibrate":calibrate,"predict":predict,"score":score}[action]()
