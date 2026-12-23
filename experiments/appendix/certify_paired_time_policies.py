"""Seal a paired accuracy certificate using independent single-source assays only."""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import beta,t

from mixed_memory_data import dump,digest
from paired_singleton_assay import SingletonAssay,CALIBRATION_DOSE,WEIGHTS
from select_paired_time_policies import OUT,D,LEVELS,MODELS,check_selected,fitted_controls,old,read,utc
from strength_swap_temporal_noise import two_record_library
from swap_replication_score import verify


def policy_inputs():
    check_selected()
    s=read(OUT/"selected_times.json")
    assert s["control_parameters"]==fitted_controls()
    return [np.array(s[k]) for k in ["free","progression"]],s["control_parameters"]


def fits_only(seed):
    libs=[]
    for m in MODELS:
        with np.load(OUT/"predictions"/f"{m}_{seed}.npz") as f:
            libs.append(f["library"].astype(float))
    return np.stack(libs)


def whitening(indices,parameters):
    c=old.covariance(parameters["rho"])[np.ix_(indices,indices)]
    return np.linalg.solve(np.linalg.cholesky(c),np.eye(5)).T/parameters["contrast_sd"]


def banks(lib,grids,parameters):
    out=[]
    for p,ix in enumerate(grids):
        white=whitening(ix,parameters)
        templates=two_record_library(np.take(lib,ix,axis=-1)@white)
        out.append((ix,white,templates,(templates**2).sum(axis=-1)))
    return out


def paired_winners(obs,bank,phase,priority):
    out=np.empty((len(bank),len(MODELS),obs.shape[1]),dtype=np.int8)
    for p,(ix,white,lib,norm) in enumerate(bank):
        q=np.concatenate(tuple(np.take(obs,ix,axis=-1)@white),axis=-1)
        for m in range(3):
            loss=norm[m,phase]-2*q@lib[m,phase].T
            best=np.minimum(loss[:,::2],loss[:,1::2])
            ties=best<=best.min(axis=1,keepdims=True)+1e-10
            winner=np.argmin(np.where(ties,priority,2.),axis=1)
            out[p,m]=winner
    return out


def paired_credits(obs,bank,pair,phase,priority):
    return paired_winners(obs,bank,phase,priority)==pair


def cp(k,n,alpha):
    if n==0:
        return (0.,1.)
    lower=0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1))
    upper=1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))
    return lower,upper


def paired_interval(plus,minus,n,resolved_fraction):
    delta=D["certificate"]["alpha_rates"]/(2*len(MODELS))
    disagree=plus+minus
    pd=cp(disagree,n,delta)
    q=cp(plus,disagree,delta)
    products=[x*(2*y-1) for x in pd for y in q]
    fraction=resolved_fraction
    return dict(positive=plus,negative=minus,queries=n,
                estimate_among_resolved=(plus-minus)/n if n else None,
                discordance_interval=pd,win_given_discordance_interval=q,
                ci=[fraction*min(products)-(1-fraction),fraction*max(products)+(1-fraction)])


def screen(assay):
    spec=D["certificate"]
    n=spec["screen_replicates"]
    threshold=t.isf(spec["alpha_screen"]/(2*len(D["seeds"])*6*5*30),df=n-1)
    rows=[]
    for seed in D["seeds"]:
        for j in range(6):
            detected=[]
            evidence={}
            for source in range(6):
                if source==j:
                    continue
                rng=np.random.default_rng([spec["screen_seed"],seed,j,source])
                records=assay.observe(seed,j,source,0,n,rng)
                stat=np.abs(records.mean(axis=0))/(records.std(axis=0,ddof=1)/np.sqrt(n))
                evidence[str(source)]=float(stat.max())
                if stat.max()>threshold:
                    detected.append(source)
            rows.append(dict(seed=seed,target=j,detected=detected,max_t=evidence))
    return rows,float(threshold)


def structure():
    schedules,_=policy_inputs()
    assert np.array_equal(*schedules)
    path=OUT/"primary_identity.json"
    facts=dict(schedule=digest(OUT/"schedule_freeze.json"),control_data=digest(OUT/"controls.npz"),
               indices=schedules[0].tolist(),interval=[0.,0.],models=MODELS,
               reason="Same times in each record, same fitted-library readout, covariance and tie rule. Every shared observation gives the same pair and credit for both policies.",
               secondary_protocol=digest(OUT/"positive_control_design.json"))
    if path.exists():
        assert all(read(path)[k]==v for k,v in facts.items())
        return
    assert not (OUT/"test_scores.json").exists()
    dump(path,dict(issued_utc=utc(),**facts))


def issue():
    schedules,params=policy_inputs()
    verify(OUT/"prediction_freeze.json",OUT/"predictions")
    verify(OUT/"fit_freeze.json",OUT/"fits")
    path=OUT/"certificate.json"
    if path.exists():
        assert read(path)["predictions"]==digest(OUT/"prediction_freeze.json")
        return
    assert not (OUT/"test_scores.json").exists()
    result=dict(issued_utc=None,schedule=digest(OUT/"schedule_freeze.json"),controls=digest(OUT/"controls.npz"),
                predictions=digest(OUT/"prediction_freeze.json"),code=digest(Path(__file__)),
                assay_code=digest(Path(__file__).with_name("paired_singleton_assay.py")),models=MODELS)
    primary_identical=np.array_equal(*schedules)
    result.update(primary_identical=bool(primary_identical))
    if primary_identical:
        structure()
        result.update(primary=dict(structural_identity=True,calibration_records=0,
                                   panels=[dict(ci=[0.,0.]) for _ in MODELS],proof=digest(OUT/"primary_identity.json")),
                      calibrated_contrast="progression minus full-window even spacing")
        reference=read(OUT/"positive_control_design.json")["reference_indices"]
        schedules=[schedules[1],np.array(reference)]
    else:
        result["calibrated_contrast"]="free minus progression"
    if not np.array_equal(*schedules):
        assay=SingletonAssay()
        spec=D["certificate"]
        rows,critical=screen(assay)
        resolved=[x for x in rows if len(x["detected"])==2]
        nscreen=assay.drawn
        dump(OUT/"singleton_screen.json",dict(targets=rows,t_critical=critical,assays=nscreen,transcript=assay.transcript.hexdigest()))
        n=spec["queries"] if resolved else 0
        rng=np.random.default_rng(spec["query_seed"])
        strata=len(resolved)*len(LEVELS)*4*2
        # A multinomial allocation is equivalent to iid uniform sampling of cases,
        # followed by grouping equal cases for batched computation.
        allocation=(rng.multinomial(n,np.full(strata,1/strata)).reshape(len(resolved),len(LEVELS),4,2)
                    if resolved else np.empty((0,3,4,2),int))
        plus=np.zeros(3,int)
        minus=np.zeros(3,int)
        right=np.zeros((2,3),int)
        last_seed=None
        for i,row in enumerate(resolved):
            seed,j=row["seed"],row["target"]
            if seed!=last_seed:
                lib=fits_only(seed)
                last_seed=seed
            sources=row["detected"]
            pair=list(combinations([s for s in range(6) if s!=j],2)).index(tuple(sources))
            for h in range(len(LEVELS)):
                bank=banks(lib[:,:,j],schedules,params[h])
                for phase in range(4):
                    for role in (0,1):
                        count=int(allocation[i,h,phase,role])
                        if not count:
                            continue
                        obs=[]
                        for r in [role,1-role]:
                            x=assay.observe(seed,j,sources[r],h,count,rng)
                            y=assay.observe(seed,j,sources[1-r],h,count,rng)
                            obs.append(WEIGHTS[0]*x+WEIGHTS[1]*y)
                        priority=rng.random((count,10))
                        correct=paired_credits(np.stack(obs),bank,pair,phase,priority)
                        right+=correct.sum(axis=-1)
                        plus+=(correct[0]&~correct[1]).sum(axis=1)
                        minus+=(correct[1]&~correct[0]).sum(axis=1)
        fraction=len(resolved)/len(rows)
        panels=[paired_interval(int(x),int(y),n,fraction) for x,y in zip(plus,minus)]
        assert assay.drawn==nscreen+4*n
        result.update(calibrated_contrast_identical=False,calibration_dose=CALIBRATION_DOSE,weights=WEIGHTS.tolist(),
                      targets=len(rows),resolved=len(resolved),screen_hash=digest(OUT/"singleton_screen.json"),
                      screen_records=nscreen,calibration_records=assay.drawn,interval_queries=n,
                      single_contrasts_for_queries=4*n,calibration_transcript=assay.transcript.hexdigest(),
                      policy_accuracy=(right/n).tolist() if n else None,panels=panels)
    result["issued_utc"]=utc()
    dump(path,result)
    dump(OUT/"certificate_freeze.json",dict(certificate=digest(path),issued_utc=result["issued_utc"]))
    print("Issued blind certificate",[(r["ci"]) for r in result["panels"]],flush=True)


if __name__=="__main__":
    (structure if sys.argv[1:]==["structure"] else issue)()
