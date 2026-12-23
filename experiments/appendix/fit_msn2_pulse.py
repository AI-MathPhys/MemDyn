"""Lock the Msn2 transfer design and freeze final-budget predictions before scoring."""
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

import fit_real_washout as original
from msn2_pulse_data import D, GENES, HELD, OBS, OUT, RAW, TRAIN, inputs, save_json, sha, stamp

DT = 2.5 / 60


def lock(create=False):
    files = ["design.json", "inputs.json", "training.npz"]
    scripts = ["fit_real_washout.py", "msn2_pulse_data.py", "fit_msn2_pulse.py"]
    spec = {name: sha(OUT / name) for name in files}
    spec.update({name: sha(Path(__file__).with_name(name)) for name in scripts})
    path = OUT / "lock.json"
    if path.exists():
        assert json.loads(path.read_text())["sha256"] == spec
    else:
        assert create and not list(OUT.glob("final_*.npz")) and not (OUT / "scores.json").exists()
        for name, digest in json.loads((OUT / "inputs.json").read_text()).items():
            assert sha(RAW / name) == digest
        save_json(path, dict(utc=stamp(), sha256=spec, held=HELD, sources=TRAIN))


def fit(model):
    lock()
    assert model in D["models"]
    assert D["updates"] == original.STEPS == 2400 and original.CHUNK == 100
    assert D["seeds"] == original.SEEDS
    original.TIME = np.r_[0., OBS / 60]
    original.functions.cache_clear()
    with np.load(OUT / "training.npz") as f:
        y = f["y"].astype(np.float32)
        tf = f["tf"]
    u = inputs(tf, DT)
    fine_u = inputs(tf[-1:], DT / 2)
    n = len(GENES)
    run, chunk = original.functions(model, n, DT)
    fine = original.functions(model, n, DT / 2)[0]
    result = {}
    for seed in original.SEEDS:
        theta, _ = ravel_pytree(original.initial(model, n, seed))
        state = theta, jnp.zeros_like(theta), jnp.zeros_like(theta), jnp.array(0., dtype=jnp.float32)
        for _ in range(original.STEPS // original.CHUNK):
            state = chunk(state, u[:-1], y)
        theta = state[0]
        assert int(state[3]) == 2400 and np.isfinite(np.asarray(theta)).all()
        result[f"weights_{seed}"] = np.asarray(theta)
        result[f"test_{seed}"] = np.asarray(run(theta, u[-1:]))[0]
        result[f"fine_{seed}"] = np.asarray(fine(theta, fine_u))[0]
        result[f"train_mse_{seed}"] = np.mean((np.asarray(run(theta, u[:-1])) - y) ** 2)
        print(model, seed, "updates", int(state[3]), "source MSE", float(result[f"train_mse_{seed}"]), flush=True)
    for value in result.values():
        assert np.isfinite(value).all()
    np.savez_compressed(OUT / f"final_{model}.npz", **result)


def seal():
    lock()
    with np.load(OUT / "training.npz") as f:
        y = f["y"]
    result = {"source_mean": y.mean(axis=0),
              "dose_matched_mean": y[[dose == HELD[1] for _, dose in TRAIN]].mean(axis=0)}
    files = {}
    for model in D["models"]:
        path = OUT / f"final_{model}.npz"
        files[path.name] = sha(path)
        with np.load(path) as f:
            result[model] = np.mean([f[f"test_{s}"] for s in D["seeds"]], axis=0)
    path = OUT / "predictions.npz"
    np.savez_compressed(path, **result)
    files[path.name] = sha(path)
    save_json(OUT / "prediction_seal.json", dict(utc=stamp(), protocol=sha(OUT / "lock.json"), sha256=files))


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "lock":
        lock(True)
    elif command == "seal":
        seal()
    else:
        fit(command)
