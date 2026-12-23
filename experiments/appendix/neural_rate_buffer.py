"""Repeat the frozen pulse benchmark under reversible binding and two training budgets."""
import argparse
import copy
import json
import shutil
from contextlib import ExitStack,contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

import neural_rate_pulse_data as pilot
from mixed_memory_data import digest,dump

ROOT=pilot.OUT.parent/"neural_rate_buffer"
PILOT=pilot.OUT
SPEC=json.loads((ROOT/"design.json").read_text())
PRIMARY=SPEC["primary_updates"]
SHORT=SPEC["sensitivity_updates"]
old_world,old_simulate=pilot.world,pilot.simulate


def folder(budget):
    if budget not in (PRIMARY,SHORT):
        raise ValueError(budget)
    return ROOT if budget==PRIMARY else ROOT/"short_budget"


def design(budget):
    d=copy.deepcopy(json.loads((PILOT/"design.json").read_text()))
    d["regimes"]=SPEC["regimes"]
    d["seeds"]=SPEC["seeds"]
    d["optimization"].update(steps=budget,starts=SPEC["starts"],batch=SPEC["batch"],checkpoint=SPEC["checkpoint_every"])
    d["test"]["innovation_seed"]=SPEC["noise_seed"]
    return d


def world(seed):
    w=old_world(seed)
    rng=np.random.default_rng([seed,655317])
    w.update(capacity=rng.uniform(.45,1.,(6,3)),binding=rng.uniform(2.5,5.5,(6,3)),
             release=rng.uniform(.22,.6,(6,3)))
    return w


def buffered_field(w,state,a):
    z=state[:,:18].reshape(-1,6,3)
    b=state[:,18:36].reshape(-1,6,3)
    h=state[:,36:54].reshape(-1,6,3)
    flux=w["binding"]*z*(w["capacity"]-b)-w["release"]*b
    dz=w["rate"]*(a[:,:,None]-z)-flux
    dh=w["rate"]*(z-h)
    dy=-w["decay"]*state[:,54:]+a@w["direct"]+state[:,36:54]@w["mix"]
    return np.column_stack((dz.reshape(-1,18),flux.reshape(-1,18),dh.reshape(-1,18),dy))


def simulate(w,regime,rows,dt=.025):
    if regime=="constant":
        return old_simulate(w,regime,rows,dt)
    if regime!="buffered":
        raise ValueError(regime)
    doses=np.tanh(pilot.pulses(rows))
    s=np.zeros((len(rows),60))
    output=[]
    for a in doses.swapaxes(0,1):
        for _ in range(round(.2/dt)):
            k1=buffered_field(w,s,a)
            k2=buffered_field(w,s+.5*dt*k1,a)
            k3=buffered_field(w,s+.5*dt*k2,a)
            k4=buffered_field(w,s+dt*k3,a)
            s+=dt*(k1+2*k2+2*k3+k4)/6
        output.append(s[:,-6:].copy())
    return np.stack(output,axis=1)


def lock(create=False):
    prior=json.loads((PILOT/"lock.json").read_text())["spec"]
    parent=json.loads((PILOT/"design.json").read_text())
    assert prior["design"]==SPEC["reference_sha256"]==digest(PILOT/"design.json")
    assert len(set(SPEC["seeds"]))==len(SPEC["seeds"]) and set(SPEC["seeds"]).isdisjoint(parent["seeds"])
    assert all(digest(Path(__file__).with_name(k))==v for k,v in prior["sources"].items())
    assert prior["controls"]==digest(pilot.PRIOR/"controls.npz")
    assert prior["schedule"]==digest(pilot.PRIOR/"selected_times.json")
    spec=dict(design=digest(ROOT/"design.json"),runner=digest(Path(__file__)),parent=digest(PILOT/"lock.json"))
    dest=ROOT/"lock.json"
    if dest.exists():
        assert json.loads(dest.read_text())["spec"]==spec
    else:
        assert create and not (ROOT/"training").exists() and not (ROOT/"fits").exists()
        dump(dest,dict(utc=pilot.now(),spec=spec))


@contextmanager
def configured(budget,include_models=True):
    out=folder(budget)
    parameters=design(budget)
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(pilot,OUT=out,D=parameters,lock=lock,world=world,simulate=simulate))
        if include_models:
            import neural_rate_pulse_fit as fit
            import neural_rate_pulse_score as scoring
            # Each budget gets a fresh optimizer closure for its own LR schedule.
            fit.functions.cache_clear()
            stack.enter_context(patch.multiple(fit,OUT=out,D=parameters,lock=lock))
            stack.enter_context(patch.multiple(scoring,OUT=out,D=parameters,lock=lock,world=world,simulate=simulate))
        yield


def prepare():
    lock(True)
    with configured(PRIMARY,False):
        pilot.training_data()
    short=folder(SHORT)
    (short/"training").mkdir(parents=True,exist_ok=True)
    # Use identical observations even on filesystems without hard links.
    for p in [ROOT/"training_freeze.json",ROOT/"lock.json",*sorted((ROOT/"training").glob("*.npz"))]:
        link=short/p.relative_to(ROOT)
        if not link.exists():
            shutil.copyfile(p, link)
        assert digest(link)==digest(p)


def fit_both(model):
    import neural_rate_pulse_fit as fitting
    assert model in design(PRIMARY)["models"]
    for budget in (PRIMARY,SHORT):
        with configured(budget):
            fitting.fit_model(model)


def evaluate():
    import neural_rate_pulse_score as scoring
    for budget in (PRIMARY,SHORT):
        with configured(budget):
            scoring.predict()
    gates={str(budget):digest(folder(budget)/"prediction_freeze.json") for budget in (PRIMARY,SHORT)}
    seal=ROOT/"both_predictions_frozen.json"
    if seal.exists():
        assert json.loads(seal.read_text())["forecasts"]==gates
    else:
        assert not any((folder(b)/"test_opened.json").exists() for b in (PRIMARY,SHORT))
        dump(seal,dict(utc=pilot.now(),forecasts=gates))
    for budget in (PRIMARY,SHORT):
        with configured(budget):
            scoring.score()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","fit","evaluate"))
    parser.add_argument("model",nargs="?")
    args=parser.parse_args()
    if args.stage=="fit":
        fit_both(args.model)
    elif args.stage=="prepare":
        prepare()
    else:
        evaluate()
