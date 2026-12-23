"""Pinned raw Msn2 microscopy data and split-specific population summaries."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stage3/neural_rate_msn2_transfer"
RAW = ROOT / "data/raw/msn2_pulse_transfer"
D = json.loads((OUT / "design.json").read_text())
GENES = D["promoters"]
TRAIN = [(minutes, dose) for minutes in D["train_minutes"] for dose in D["train_nM"]]
HELD = (D["held"]["minutes"], D["held"]["nM"])
GRID = np.arange(0., 120.01, 2.5)
OBS = np.arange(5., 120.01, 5.)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def filename(gene, pulse):
    minutes, dose = pulse
    label = "3uM" if dose == 3000 else f"{dose}nM"
    return f"{gene}_DM_{minutes}min_{label}_size.mat"


def fetch():
    import requests
    rev = D["git_revision"]
    owner = "zechnerlab/PromoterManifest"
    response = requests.get(f"https://api.github.com/repos/{owner}/git/trees/{rev}?recursive=1", timeout=40)
    response.raise_for_status()
    tree = {v["path"]: v["sha"] for v in response.json()["tree"]}
    jobs = [(g, p) for p in TRAIN + [HELD] for g in GENES]
    RAW.mkdir(parents=True, exist_ok=True)

    def one(job):
        gene, pulse = job
        name = filename(gene, pulse)
        key = f"Data/MSN2/{gene}/{name}"
        path = RAW / name
        for attempt in range(4):
            try:
                if path.exists():
                    data = path.read_bytes()
                else:
                    response = requests.get(f"https://raw.githubusercontent.com/{owner}/{rev}/{key}", timeout=60)
                    response.raise_for_status()
                    data = response.content
                digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                if digest != tree[key]:
                    raise ValueError(f"Git hash mismatch for {name}")
                if not path.exists():
                    path.write_bytes(data)
                return name, hashlib.sha256(data).hexdigest()
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
    with ThreadPoolExecutor(max_workers=8) as pool:
        manifest = dict(pool.map(one, jobs))
    save_json(OUT / "inputs.json", manifest)
    print("Verified raw files", len(manifest), flush=True)


def population(gene, pulse, field, times):
    path = RAW / filename(gene, pulse)
    d = loadmat(path, variable_names=["time", "pulse_parameters", "inhibitor_conc", field], squeeze_me=True)
    minutes, dose = pulse
    assert list(np.ravel(d["pulse_parameters"])) == [1, minutes]
    assert int(d["inhibitor_conc"]) == dose
    time_grid = d["time"]
    x = d[field]
    assert x.ndim == 2 and x.shape[1] == len(time_grid)
    mean = np.nanmean(x, axis=0)
    idx = np.searchsorted(time_grid, times)
    assert np.allclose(time_grid[idx], times)
    assert (time_grid < 0).any()
    centered = mean[idx] - mean[time_grid < 0].mean()
    assert np.isfinite(centered).all()
    return centered, x.shape[0]


def response(pulse):
    return np.stack([population(g, pulse, "YFP_molecules", OBS)[0] for g in GENES], axis=1)


def driver(pulse):
    profiles = [population(g, pulse, "MSN2_RFP", GRID)[0] for g in GENES]
    return np.mean(profiles, axis=0)


def inputs(drivers, dt):
    starts = np.arange(round(2 / dt)) * dt
    times = np.stack([starts, starts + dt / 2], axis=1)
    return np.asarray([np.interp(times, GRID / 60, x) for x in drivers], dtype=np.float32)


def prepare():
    # Only measured TF is decoded from test files in this stage.
    assert HELD not in TRAIN and all(p[0] != HELD[0] for p in TRAIN)
    y = np.stack([response(p) for p in TRAIN])
    scales = np.maximum(1., np.sqrt((y ** 2).mean(axis=(0, 1))))
    tf = np.stack([driver(p) for p in TRAIN + [HELD]])
    tf_scale = np.max(np.abs(tf[:-1]))
    assert tf_scale > 0
    np.savez_compressed(OUT / "training.npz", y=y / scales, scales=scales, tf=tf / tf_scale,
                        tf_scale=tf_scale, train=TRAIN, held=HELD, promoters=GENES, minutes=OBS)
    print("Source data", y.shape, "measured TF grid", tf.shape, flush=True)


if __name__ == "__main__":
    import sys
    {"fetch": fetch, "prepare": prepare}[sys.argv[1]]()
