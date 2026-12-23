"""Prepare mixed-mechanism training data and paired intervention probes."""
from pathlib import Path
import hashlib
import json

import numpy as np

from directed_memory_data import N, parameters, reference, schedules

OUT = Path(__file__).resolve().parents[1] / "results/stage3/mixed_directed_memory"
PAIRS = [(source, target) for source in range(N) for target in range(N) if source != target]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_world(seed):
    world = parameters(seed, "hidden_mediators")
    # The existing reference field adds the oscillator for this flag while
    # retaining the independently specified nonzero delayed matrix M.
    world["case"] = "hidden_common_cause"
    rng = np.random.default_rng(39000 + seed)
    order = rng.permutation(N)
    for key in ("A", "M", "adjacency"):
        world[key] = np.asarray(world[key])[np.ix_(order, order)].tolist()
    for key in ("decay", "rate"):
        world[key] = np.asarray(world[key])[order].tolist()
    loading = np.zeros(N)
    loading[4:] = rng.uniform(.4, .6, 2) * rng.choice([-1, 1], 2)
    phase = rng.uniform(-np.pi, np.pi)
    world["cause_loading"] = loading[order].tolist()
    world["cause_initial"] = (.6 * np.array([np.cos(phase), np.sin(phase)])).tolist()
    return world


def probes(release):
    steps = 80
    inputs = np.zeros((2 * len(PAIRS), steps, N))
    clamps = np.ones_like(inputs, dtype=bool)
    values = np.zeros_like(inputs)
    for k, (source, target) in enumerate(PAIRS):
        twin = slice(2*k, 2*k+2)
        if release:
            clamps[twin, 20:, target] = False
            values[2*k+1, :20, source] = .2
        else:
            clamps[twin, :, target] = False
            values[2*k+1, :, source] = .2
    return inputs, clamps, values


def simulate(world, inputs):
    return np.stack([reference(world, u, c, v) for u, c, v in zip(*inputs)])


def generate():
    design = json.loads((OUT / "design.json").read_text())
    for folder in ("train", "test_inputs", "truth", "fits", "predictions"):
        (OUT / folder).mkdir(exist_ok=True)
    files = [OUT / "design.json"]
    for seed in design["seeds"]:
        world = make_world(seed)
        rng = np.random.default_rng(100000 + seed)
        train = {}
        for split in ("train", "validation", "test"):
            inputs, families = schedules(split)
            clean = simulate(world, inputs)
            noisy = np.repeat(clean, 2, axis=0)
            noisy += rng.normal(0, .015, noisy.shape)
            if split == "test":
                path = OUT / "test_inputs" / f"{seed}.npz"
                np.savez_compressed(path, U=inputs[0], C=inputs[1], V=inputs[2], families=families)
                files.append(path)
                path = OUT / "truth" / f"{seed}.npz"
                np.savez_compressed(path, clean=clean, noisy=noisy)
                files.append(path)
            else:
                for key, array in zip(("U", "C", "V"), inputs):
                    train[f"{split}_{key}"] = np.repeat(array, 2, axis=0)
                train[f"{split}_Y"] = noisy
        path = OUT / "train" / f"{seed}.npz"
        train["scale"] = np.maximum(np.sqrt(np.mean(train["train_Y"]**2, axis=(0,1))), .05)
        train["sensor"] = np.zeros(N)
        np.savez_compressed(path, **train)
        files.append(path)
        path = OUT / "truth" / f"{seed}.json"
        dump(path, world)
        files.append(path)
        print("Prepared network", seed, flush=True)
    dump(OUT / "data_freeze.json", {p.relative_to(OUT).as_posix():digest(p) for p in files})


if __name__ == "__main__":
    if (OUT / "data_freeze.json").exists():
        raise SystemExit("This dataset is already frozen.")
    generate()

