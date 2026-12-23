"""Open the combined-pulse benchmark only after the paired certificate is sealed."""
from pathlib import Path

import numpy as np
from scipy.stats import t

from certify_paired_time_policies import banks, fits_only, paired_winners, policy_inputs
from cancelling_pulse_templates import candidates
from mixed_memory_data import digest, dump
from select_paired_time_policies import D, LEVELS, MODELS, OUT, SIGMA, old, read, utc
from swap_replication_design import exact_library
from swap_replication_score import verify


def open_test():
    grids, params = policy_inputs()
    cert = read(OUT/"certificate.json")
    freeze = read(OUT/"certificate_freeze.json")
    assert freeze["certificate"] == digest(OUT/"certificate.json")
    assert freeze["issued_utc"] == cert["issued_utc"]
    for key, file in [("predictions","prediction_freeze.json"),("controls","controls.npz"),
                      ("schedule","schedule_freeze.json"),("screen_hash","singleton_screen.json")]:
        assert cert[key] == digest(OUT/file)
    assert cert["code"] == digest(Path(__file__).with_name("certify_paired_time_policies.py"))
    assert cert["assay_code"] == digest(Path(__file__).with_name("paired_singleton_assay.py"))
    assert cert["primary"]["proof"] == digest(OUT/"primary_identity.json")
    assert read(OUT/"primary_identity.json")["secondary_protocol"] == digest(OUT/"positive_control_design.json")
    verify(OUT/"prediction_freeze.json",OUT/"predictions")
    verify(OUT/"fit_freeze.json",OUT/"fits")
    stamp=OUT/"test_opened.json"
    if not stamp.exists():
        dump(stamp,dict(opened_utc=utc(),certificate=digest(OUT/"certificate_freeze.json")))
    assert read(stamp)["opened_utc"] >= cert["issued_utc"]
    assert read(stamp)["certificate"] == digest(OUT/"certificate_freeze.json")
    verify(OUT/"data_freeze.json",OUT)
    return grids+[np.array(read(OUT/"positive_control_design.json")["reference_indices"])],params


def direct_check(lib,obs,priority,indices,param,winners):
    """Check a sample of the fast scorer against both full quadratic errors."""
    diff=np.take(obs[:,:3],indices,axis=-1)
    cov=param["contrast_sd"]**2 * old.covariance(param["rho"])[np.ix_(indices,indices)]
    joint=np.kron(np.eye(2),cov)
    raw=np.take(lib,indices,axis=-1)
    for model,library in enumerate(raw):
        for r in range(diff.shape[1]):
            loss=np.empty((10,2))
            for role in (0,1):
                residual=(diff[:,r][None,:,:]-library[:,[role,1-role]]).reshape(10,10)
                loss[:,role]=(residual*np.linalg.solve(joint,residual.T).T).sum(axis=1)
            best=loss.min(axis=1)
            choices=np.flatnonzero(best<=best.min()+1e-10)
            assert choices[np.argmin(priority[r,choices])]==winners[model,r]


def evaluate():
    grids,params=open_test()
    n=D["test"]["draws"]
    factor=[SIGMA*np.linalg.cholesky(old.covariance(level)).T for level in LEVELS]
    shape=(len(D["seeds"]),6,len(LEVELS),len(grids),len(MODELS))
    counts=np.zeros(shape,dtype=np.int64)
    screen={(r["seed"],r["target"]):r["detected"] for r in read(OUT/"singleton_screen.json")["targets"]}
    screened=0
    id_differences=np.zeros(len(MODELS),np.int64)
    checked=0
    for k,seed in enumerate(D["seeds"]):
        lib=fits_only(seed)
        with np.load(OUT/"truth"/f"{seed}.npz") as f:
            curves,parents=f["curves"],f["parents"]
        for j,both in enumerate(parents):
            sources=sorted(both.tolist())
            found=screen[seed,j]
            if len(found)==2:
                assert sources==found
                screened+=1
            pair=candidates(j)[0].index(tuple(sources))
            means=exact_library(curves,j)[pair]
            templates=[banks(lib[:,:,j],grids,par) for par in params]
            rng=np.random.default_rng([D["test"]["noise_seed"],seed,j])
            for phase in range(4):
                for role in (0,1):
                    noise=rng.standard_normal((2,n,30))
                    priority=rng.random((n,10))
                    for h,chol in enumerate(factor):
                        obs=means[[role,1-role],None,:]+noise@chol
                        winners=paired_winners(obs,templates[h],phase,priority)
                        id_differences+=(winners[0]!=winners[1]).sum(axis=1)
                        counts[k,j,h]+=(winners==pair).sum(axis=-1)
                        if j==0 and phase==role==0:
                            for p in (0,2):
                                direct_check(lib[:,phase,j],obs,priority,grids[p],params[h],winners[p])
                                checked+=3*len(MODELS)
        print("Scored network",seed,flush=True)
    assert not id_differences.any()
    raw=OUT/"target_counts.npz"
    np.savez_compressed(raw,correct=counts,denominator_per_stratum=8*n,seeds=D["seeds"],rho=LEVELS,
                        policies=["free","progression","full_window"],models=MODELS)
    rates=counts/(8*n)
    overall=rates.mean(axis=(0,1,2))
    per_network=rates.mean(axis=(1,2))
    contrast=per_network[:,1]-per_network[:,2]
    mean=contrast.mean(axis=0)
    half=t.ppf(1-.05/(2*len(MODELS)),len(contrast)-1)*contrast.std(axis=0,ddof=1)/np.sqrt(len(contrast))
    panels=read(OUT/"certificate.json")["panels"]
    rows=[]
    for m,model in enumerate(MODELS):
        lo,hi=panels[m]["ci"]
        rows.append(dict(model=model,free=float(overall[0,m]),progression=float(overall[1,m]),
                     full_window=float(overall[2,m]),primary_gap=float(overall[0,m]-overall[1,m]),
                     secondary_gap=float(mean[m]),secondary_simultaneous_network_t_ci=[mean[m]-half[m],mean[m]+half[m]],
                     positive_networks=int((contrast[:,m]>0).sum()),inside_certificate=bool(lo<=mean[m]<=hi)))
    np.testing.assert_allclose(overall,counts.sum(axis=(0,1,2))/(len(contrast)*6*len(LEVELS)*8*n))
    dump(OUT/"test_scores.json",dict(completed_utc=utc(),certificate=digest(OUT/"certificate_freeze.json"),
         evaluator=digest(Path(__file__)),raw_counts=digest(raw),per_model_queries=int(np.prod(shape[:3])*8*n),
         different_primary_ids=id_differences.tolist(),known_support_checks=screened,
         direct_quadratic_id_checks=checked,rows=rows,by_rho=rates.mean(axis=(0,1)).tolist(),
         secondary_by_network=contrast.tolist()))
    print(rows,flush=True)


if __name__=="__main__":
    evaluate()
