"""Audit promoter contributions and intervene on frozen Msn2 filter states."""
from pathlib import Path

import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.special import expit

import fit_real_washout as fit
import msn2_pulse_data as single
import msn2_repeated_pulses as repeated

OUT = repeated.OUT.parent / "msn2_memory_reset"
DESIGN = repeated.read(OUT / "design.json")
GENES = repeated.GENES
OBS = single.OBS
MODEL = "neural_rate_gw"
MODES = ("intact", "reset", "gap_start", "last_only")
DT = 2.5 / 60


def replay(p, driver, s, dt, mode, replace_at_off=None):
    u = single.inputs([driver], dt)[0].astype(float)
    starts = np.arange(1, s["n"]) * (repeated.D["pulse_width_min"] + s["gap"])
    events = {"intact": [], "reset": starts, "gap_start": starts - s["gap"], "last_only": starts[-1:]}
    event_times = np.asarray(events[mode])
    reset_steps = set(np.rint(event_times / (60 * dt)).astype(int))
    np.testing.assert_allclose(sorted(reset_steps), event_times / (60 * dt))
    off_step = round(repeated.last_off(s) / (60 * dt))
    assert all(0 < k < off_step for k in reset_steps)
    decay = .1 + np.logaddexp(0, p["decay"])

    def field(x, raw):
        z, h, y = x[:3], x[3:6], x[6:]
        a = np.tanh(raw)
        hidden = np.tanh(a * p["input"][0] + z[:, None] * p["input"][1]
                         + h[:, None] * p["input"][2] + p["bias"])
        logits = p["rate"] + (raw > .1) * p["on"] + (hidden * p["output"]).sum(axis=1)
        rates = .05 + 13.95 * expit(logits)
        return np.r_[rates * (a-z), rates * (z-h), -decay*y + a*p["direct"][0] + h@p["mix"]]

    state = np.zeros(6 + len(GENES))
    values = [state.copy()]
    for k, (start, mid) in enumerate(u):
        if k in reset_steps:
            state[:6] = 0.
        if replace_at_off is not None and k == off_step:
            state[6:] = replace_at_off
        half = state + .5 * dt * field(state, start)
        state = state + dt * field(half, mid)
        values.append(state.copy())
    idx = np.rint(OBS/(60*dt)).astype(int)
    return np.stack(values)[idx, 6:]


def run():
    repeated.lock()
    seal = repeated.read(repeated.OUT / "prediction_seal.json")
    assert seal["predictions"] == single.sha(repeated.OUT / "predictions.npz") == DESIGN["parent_prediction_sha256"]
    assert seal["lock"] == single.sha(repeated.OUT / "lock.json")
    assert seal["raw"] == single.sha(repeated.OUT / "inputs.json")
    repeated.verify(repeated.read(repeated.OUT / "inputs.json"), repeated.RAW)
    prev_scores = repeated.read(repeated.OUT / "scores.json")
    assert prev_scores["seal"] == single.sha(repeated.OUT / "prediction_seal.json")
    chosen = [i for i,s in enumerate(repeated.SCHEDULES) if s["id"] in DESIGN["schedules"]]
    assert [repeated.SCHEDULES[i]["id"] for i in chosen] == DESIGN["schedules"]
    params = []
    with np.load(single.OUT / f"final_{MODEL}.npz") as weights:
        _, unpack = ravel_pytree(fit.initial(MODEL, len(GENES), 0))
        for seed in repeated.SEEDS:
            params.append({k:np.asarray(v, dtype=float) for k,v in unpack(weights[f"weights_{seed}"]).items()})
    with np.load(single.OUT / "training.npz") as training:
        scales = training["scales"]
    results, saved = {}, {}
    worst_replay = 0.
    with np.load(repeated.OUT / "predictions.npz") as old:
        for i in chosen:
            s = repeated.SCHEDULES[i]
            driver = old["drivers"][i]
            off = repeated.last_off(s)
            post = OBS > off
            assert post.sum() == prev_scores["frames"][i]
            truth = np.stack([repeated.measured(s,g,"YFP_molecules",OBS) for g in GENES], axis=1) / scales
            trajectories = {mode:np.stack([replay(p,driver,s,DT,mode) for p in params]) for mode in MODES}
            trajectories["latent"] = old["latent_ode_seeds"][:,i]
            trajectories["reset_fine"] = np.stack([replay(p,driver,s,DT/2,"reset") for p in params])
            trajectories["latent_fine"] = old["latent_ode_fine"][i:i+1]
            trajectories["intact_fine"] = old[MODEL+"_fine"][i:i+1]
            sealed = old[MODEL+"_seeds"][:,i]
            np.testing.assert_allclose(trajectories["intact"], sealed, rtol=2e-5, atol=1e-5)
            worst_replay = max(worst_replay, float(np.max(np.abs(trajectories["intact"]-sealed))))
            first_later_onset = repeated.D["pulse_width_min"] + s["gap"]
            before_reset = OBS <= first_later_onset
            np.testing.assert_array_equal(trajectories["reset"][:,before_reset], trajectories["intact"][:,before_reset])
            # Replace only the reporter value at shutoff in the reset history.
            # Future filter states and their production follow the reset path.
            hybrid = []
            for seed_idx,p in enumerate(params):
                intact_off = trajectories["intact"][seed_idx, OBS == off][0]
                h = replay(p,driver,s,DT,"reset",replace_at_off=intact_off)
                hybrid.append(h)
                reset_off = trajectories["reset"][seed_idx, OBS == off][0]
                lam = .1 + np.logaddexp(0,p["decay"])
                factor = 1-DT*lam+.5*(DT*lam)**2
                steps = np.rint((OBS[post]-off)/(60*DT)).astype(int)
                expected = (intact_off-reset_off)*factor**steps[:,None]
                np.testing.assert_allclose((h-trajectories["reset"][seed_idx])[post], expected, atol=1e-10)
            avg = {k:v.mean(axis=0) for k,v in trajectories.items()}
            mse = {k:np.mean((v[post]-truth[post])**2, axis=0) for k,v in avg.items()}
            bias = {k:np.mean(v[post]-truth[post],axis=0) for k,v in avg.items()}
            margin = mse["latent"]-mse["intact"]
            carry = (np.mean(hybrid,axis=0)-avg["reset"])[post].mean(axis=0)
            ongoing = (avg["intact"]-np.mean(hybrid,axis=0))[post].mean(axis=0)
            assert np.allclose(carry+ongoing,bias["intact"]-bias["reset"])
            promoters = {g:dict(mse={k:v[j] for k,v in mse.items()}, latent_minus_intact=margin[j],
                               signed_share=margin[j]/margin.sum(), mean_bias={k:bias[k][j] for k in ("intact","latent","reset")},
                               shift_attributable_to_reporter_at_off=carry[j],
                               shift_attributable_to_production_after_off=ongoing[j])
                         for j,g in enumerate(GENES)}
            panels = {}
            for label, idx in {"all":np.arange(len(GENES)),"without_SIP18":np.nonzero(np.array(GENES)!="SIP18")[0]}.items():
                panels[label] = dict(mse={k:v[idx].mean() for k,v in mse.items()},
                                     by_seed={k:np.mean((v[:,post,:][:,:,idx]-truth[post][:,idx])**2,axis=(1,2)).tolist()
                                              for k,v in trajectories.items() if k in ["intact","reset","latent"]})
                for k, original in [("intact",MODEL),("latent","latent_ode")]:
                    np.testing.assert_allclose(panels[label]["mse"][k],
                        prev_scores["models"][original][label]["by_schedule"][i], atol=1e-6)
            results[s["id"]] = dict(last_off=off,post_frames=int(post.sum()), panels=panels,promoters=promoters)
            saved.update({f"pulse{s['n']}_{k}":v for k,v in avg.items()})
            saved[f"pulse{s['n']}_observed"] = truth
            saved[f"pulse{s['n']}_driver"] = driver
    dest = OUT / "traces.npz"
    np.savez_compressed(dest, time_min=OBS, promoters=GENES, **saved)
    single.save_json(OUT/"scores.json",dict(utc=single.stamp(),design=single.sha(OUT/"design.json"),
         implementation=single.sha(Path(__file__)),predictions=single.sha(dest),seeds=repeated.SEEDS,
         source_seal=single.sha(repeated.OUT/"prediction_seal.json"),max_intact_replay_error=worst_replay,results=results))
    for schedule,r in results.items():
        print(schedule, {k:round(v,5) for k,v in r["panels"]["all"]["mse"].items()})
        print([(g,round(row["latent_minus_intact"],5),round(row["signed_share"],3)) for g,row in r["promoters"].items()])


if __name__ == "__main__":
    run()
