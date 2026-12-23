"""Transfer the sealed single-pulse Msn2 fits to every frequency-modulated schedule."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import msn2_pulse_data as single

OUT = single.OUT.parent / "msn2_repeated_pulses"
RAW = single.RAW.parent / "msn2_repeated_pulses"
D = json.loads((OUT / "design.json").read_text())
SCHEDULES = D["schedules"]
GENES = single.GENES
MODELS = single.D["models"]
SEEDS = single.D["seeds"]
MEANS = ["source_mean", "dose_matched_mean"]


def read(path):
    return json.loads(path.read_text())


def verify(paths, folder):
    for name, value in paths.items():
        assert single.sha(folder / name) == value, name


def lock(create=False):
    parent = single.OUT
    parent_lock = parent / "lock.json"
    digest = single.sha(parent_lock)
    assert digest == D["original_primary_lock_sha256"]
    receipt = read(parent / "prediction_seal.json")
    assert receipt["protocol"] == digest and single.D["git_revision"] == D["revision"]
    verify(receipt["sha256"], parent)
    originals = read(parent_lock)["sha256"]
    for name, value in originals.items():
        base = Path(__file__).parent if name.endswith(".py") else parent
        verify({name: value}, base)
    assert len({(s["n"], s["gap"]) for s in SCHEDULES}) == len(SCHEDULES) == 10
    hashes = dict(design=single.sha(OUT / "design.json"), implementation=single.sha(Path(__file__)),
                  parent_prediction_receipt=single.sha(parent / "prediction_seal.json"), parent_lock=digest)
    path = OUT / "lock.json"
    if path.exists():
        assert read(path)["sha256"] == hashes
    else:
        assert create and not (OUT / "prediction_seal.json").exists() and not (OUT / "scores.json").exists()
        single.save_json(path, dict(utc=single.stamp(), sha256=hashes))


def name(g, s):
    return f"{g}_{s['id']}_size.mat"


def fetch():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    rev = D["revision"]
    owner = "zechnerlab/PromoterManifest"
    resp = requests.get(f"https://api.github.com/repos/{owner}/git/trees/{rev}?recursive=1", timeout=45)
    resp.raise_for_status()
    paths = {v["path"]: v["sha"] for v in resp.json()["tree"]}
    jobs = [(g, s) for g in GENES for s in SCHEDULES]
    requested = {f"Data/MSN2/{g}/{name(g,s)}" for g, s in jobs}
    archive = {p for p in paths if p.endswith("_size.mat") and "_FM" in p
               and any(p.startswith(f"Data/MSN2/{g}/") for g in GENES)}
    assert requested == archive
    RAW.mkdir(parents=True, exist_ok=True)

    def download(job):
        g, s = job
        path = RAW / name(g, s)
        key = f"Data/MSN2/{g}/{path.name}"
        if path.exists():
            blob = path.read_bytes()
        else:
            with requests.Session() as session:
                session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=.5,
                              status_forcelist=[429, 500, 502, 503, 504])))
                resp = session.get(f"https://raw.githubusercontent.com/{owner}/{rev}/{key}", timeout=60)
                resp.raise_for_status()
                blob = resp.content
        assert hashlib.sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest() == paths[key]
        if not path.exists():
            path.write_bytes(blob)
        return path.name, hashlib.sha256(blob).hexdigest()
    with ThreadPoolExecutor(max_workers=8) as pool:
        manifest = dict(pool.map(download, jobs))
    single.save_json(OUT / "inputs.json", manifest)
    print(f"Verified {len(manifest)} files against pinned Git blobs")


def last_off(s):
    return s["n"] * D["pulse_width_min"] + (s["n"] - 1) * s["gap"]


def measured(s, g, field, grid):
    keys = ["time", "pulse_parameters", "inhibitor_conc", field]
    d = loadmat(RAW / name(g, s), variable_names=keys, squeeze_me=True)
    assert int(d["inhibitor_conc"]) == D["inhibitor_nM"]
    np.testing.assert_array_equal(d["pulse_parameters"], [s["n"], D["pulse_width_min"], s["gap"]])
    frame = d[field]
    t = d["time"]
    assert frame.ndim == 2 and frame.shape[1] == len(t) and (t < 0).any()
    idx = np.searchsorted(t, grid)
    np.testing.assert_array_equal(t[idx], grid)
    mean = np.nanmean(frame, axis=0)
    trace = mean[idx] - mean[t < 0].mean()
    assert np.isfinite(trace).all()
    return trace


def predict():
    import fit_real_washout as ode
    from fit_msn2_pulse import DT
    verify(read(OUT / "inputs.json"), RAW)
    with np.load(single.OUT / "training.npz") as f:
        scale = f["tf_scale"].item()
        prev_driver = f["tf"][-1]
        np.testing.assert_array_equal(f["promoters"], GENES)
    drivers = np.array([np.mean([measured(s, g, "MSN2_RFP", single.GRID) for g in GENES], axis=0) / scale
                        for s in SCHEDULES])
    ode.TIME = np.r_[0., single.OBS / 60]
    ode.functions.cache_clear()
    n = len(GENES)
    out = {"drivers": drivers}
    with np.load(single.OUT / "predictions.npz") as prev:
        for model in MEANS:
            out[model] = np.broadcast_to(prev[model], (len(SCHEDULES), len(single.OBS), n))
        for model in MODELS:
            with np.load(single.OUT / f"final_{model}.npz") as f:
                for step, suffix in [(DT, ""), (DT/2, "_fine")]:
                    run, _ = ode.functions(model, n, step)
                    u = single.inputs(drivers, step)
                    forecasts = np.stack([np.asarray(run(f[f"weights_{seed}"], u)) for seed in SEEDS])
                    assert np.isfinite(forecasts).all()
                    out[model + suffix] = forecasts.mean(axis=0)
                    if not suffix:
                        out[model + "_seeds"] = forecasts
                        replay = np.mean([np.asarray(run(f[f"weights_{seed}"], single.inputs([prev_driver], step)))[0]
                                          for seed in SEEDS], axis=0)
                        np.testing.assert_allclose(replay, prev[model], atol=2e-6, rtol=1e-5)
    path = OUT / "predictions.npz"
    seal_path = OUT / "prediction_seal.json"
    if seal_path.exists():
        assert read(seal_path)["predictions"] == single.sha(path)
        with np.load(path) as sealed:
            for k, v in out.items():
                np.testing.assert_allclose(v, sealed[k], atol=2e-6, rtol=1e-5)
        return
    np.savez_compressed(path, **out)
    single.save_json(seal_path, dict(utc=single.stamp(), lock=single.sha(OUT/"lock.json"),
                     raw=single.sha(OUT/"inputs.json"), predictions=single.sha(path)))


def mse_by_schedule(err, off, horizon):
    rows = []
    for i, stop in enumerate(off):
        mask = (single.OBS > stop) & (single.OBS <= stop + horizon)
        assert mask.any()
        rows.append(np.mean(err[i, mask] ** 2, axis=0))
    return np.stack(rows)


def score():
    seal = read(OUT / "prediction_seal.json")
    assert seal["predictions"] == single.sha(OUT / "predictions.npz")
    assert seal["lock"] == single.sha(OUT / "lock.json") and seal["raw"] == single.sha(OUT / "inputs.json")
    verify(read(OUT / "inputs.json"), RAW)
    with np.load(single.OUT / "training.npz") as f:
        scales = f["scales"]
    truth = np.stack([np.stack([measured(s, g, "YFP_molecules", single.OBS) for g in GENES], axis=-1)
                      for s in SCHEDULES]) / scales
    off = [last_off(s) for s in SCHEDULES]
    out = {}
    with np.load(OUT / "predictions.npz") as pred:
        for model in MODELS + MEANS:
            err = pred[model] - truth
            full = mse_by_schedule(err, off, np.inf)
            early = mse_by_schedule(err, off, 40)
            group = {}
            for label, genes in [("all", GENES), ("without_SIP18", [g for g in GENES if g != "SIP18"])]:
                idx = [GENES.index(g) for g in genes]
                group[label] = dict(primary=full[:,idx].mean(), first40=early[:,idx].mean(),
                                    by_schedule=full[:,idx].mean(axis=1).tolist())
                if model in MODELS:
                    seed_errors = pred[model + "_seeds"] - truth
                    group[label]["seeds"] = [mse_by_schedule(e, off, np.inf)[:,idx].mean() for e in seed_errors]
                    group[label]["half_step"] = mse_by_schedule(pred[model+"_fine"]-truth, off, np.inf)[:,idx].mean()
            group["by_promoter"] = dict(zip(GENES, full.mean(axis=0)))
            out[model] = group
    single.save_json(OUT / "scores.json", dict(utc=single.stamp(), seal=single.sha(OUT / "prediction_seal.json"),
                     schedules=[s["id"] for s in SCHEDULES], last_off=off,
                     frames=[int((single.OBS > t).sum()) for t in off], models=out))
    for model, result in out.items():
        print(model, *(f"{result[key]['primary']:.7f}" for key in ["all", "without_SIP18"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["lock", "fetch", "predict", "score"])
    action = parser.parse_args().action
    lock(create=action == "lock")
    if action != "lock":
        {"fetch": fetch, "predict": predict, "score": score}[action]()
