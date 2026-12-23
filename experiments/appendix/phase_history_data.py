"""Generate noisy physical histories and preserve the full simulated state across time zero."""
import json
from pathlib import Path
import numpy as np

from directed_memory_data import reference, schedules
from mixed_memory_data import make_world, digest, dump, probes

OUT = Path(__file__).resolve().parents[1] / "results/stage3/phase_history"
DESIGN = json.loads((OUT/"design.json").read_text())
HISTORY_STEPS = 40  # solver steps of 0.1


def with_history(world, angle, schedule):
    params = dict(world, cause_initial=(.6*np.array([np.cos(angle),np.sin(angle)])).tolist())
    extended = [np.concatenate([np.zeros((HISTORY_STEPS,6),dtype=a.dtype),a]) for a in schedule]
    trajectory = reference(params,*extended)
    return trajectory[:20],trajectory[20:]


def features(history):
    return history.reshape((-1,4,5,6)).mean(axis=2).reshape((-1,24))


def generate():
    if (OUT/"data_freeze.json").exists():
        raise FileExistsError("The phase dataset has already been frozen")
    for folder in ("source","inputs","truth","fits","predictions"):
        (OUT/folder).mkdir(exist_ok=True)
    files = [OUT/"design.json"]
    for seed in DESIGN["seeds"]:
        world=make_world(seed)
        rng=np.random.default_rng(713000+seed)
        source={}
        for split in ("train","validation","test"):
            schedule_set,families=schedules(split)
            angles=[]
            histories=[]
            curves=[]
            controls=[]
            for schedule in zip(*schedule_set):
                origin=rng.uniform(0,2*np.pi)
                four=np.mod(origin+np.pi/2*rng.permutation(4),2*np.pi)
                for angle in four:
                    hist,curve=with_history(world,angle,schedule)
                    histories.append(hist+rng.normal(0,.015,hist.shape))
                    curves.append(curve)
                    angles.append(angle)
                    if split=="test":
                        control_hist,control=with_history(world,angle,[np.zeros_like(a) for a in schedule])
                        np.testing.assert_allclose(hist,control_hist,atol=2e-8,rtol=0)
                        controls.append(control)
            clean=np.stack(curves)
            noisy=clean+rng.normal(0,.015,clean.shape)
            arrays=dict(zip(("U","C","V"),[np.repeat(a,4,axis=0) for a in schedule_set]))
            arrays["H"]=np.stack(histories)
            if split=="test":
                dest=OUT/"inputs"/f"{seed}.npz"
                np.savez_compressed(dest,**arrays,families=np.repeat(families,4))
                files.append(dest)
                dest=OUT/"truth"/f"{seed}.npz"
                np.savez_compressed(dest,clean=clean,noisy=noisy,control=controls,angles=angles)
                files.append(dest)
            else:
                source.update({f"{split}_{k}":v for k,v in dict(arrays,Y=noisy).items()})
        f=features(source["train_H"])
        source.update(center=f.mean(axis=0),spread=np.maximum(f.std(axis=0),.02),
                      scale=np.maximum(np.sqrt((source["train_Y"]**2).mean(axis=(0,1))),.05))
        dest=OUT/"source"/f"{seed}.npz"
        np.savez_compressed(dest,**source)
        files.append(dest)
        print("Generated",seed,flush=True)
    dump(OUT/"data_freeze.json",{p.relative_to(OUT).as_posix():digest(p) for p in files})


def oracle():
    for seed in DESIGN["seeds"]:
        dest=OUT/"truth"/f"probes_{seed}.npz"
        if dest.exists():
            continue
        with np.load(OUT/"truth"/f"{seed}.npz") as data:
            angles=data["angles"][:4]
        world=make_world(seed)
        out={}
        for name,release in (("step",False),("release",True)):
            schedules_for_probe=list(zip(*probes(release)))
            out[name]=np.stack([[with_history(world,angle,sch)[1] for sch in schedules_for_probe] for angle in angles])
        np.savez_compressed(dest,**out)
        print("Generated oracle contrasts",seed,flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:] == ["oracle"]:
        oracle()
    else:
        generate()

