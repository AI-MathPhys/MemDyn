"""Unseal test outcomes only after all model/prediction and numerical audits."""
from pathlib import Path
import hashlib
import json
import numpy as np
from directed_memory_data import reference

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/stage3/directed_memory_pilot'
MODELS=['directed_memory','state_space','latent_ODE','neural_delay']
PAIRS=[(i,j) for i in range(6) for j in range(6) if i!=j]


def ranking(y,s):
    y=np.asarray(y,bool);s=np.asarray(s);order=np.argsort(-s,kind='stable');yy=y[order];ss=s[order]
    ends=np.r_[np.flatnonzero(ss[1:]!=ss[:-1]),len(ss)-1]
    tp=np.cumsum(yy)[ends];precision=tp/(ends+1);recall=tp/max(y.sum(),1)
    ap=float(np.sum(np.diff(np.r_[0,recall])*precision))
    diff=s[y][:,None]-s[~y][None,:]
    return ap,float(np.mean((diff>0)+.5*(diff==0)))


def edge_values(pred):
    contrasts=np.stack([(pred[2*k+1,:,j]-pred[2*k,:,j])/.2 for k,(i,j) in enumerate(PAIRS)])
    return np.sqrt(np.mean(contrasts**2,axis=1)),np.mean(contrasts,axis=1)


def metrics(pred,clean,noisy,scale,unforced):
    e=((pred-clean)/scale[None,None])**2
    noisy_e=((np.repeat(pred,2,axis=0)-noisy)/scale[None,None])**2
    mask=np.broadcast_to(unforced[:,None,:],e.shape)
    return dict(mse=float(e.mean()),noisy_mse=float(noisy_e.mean()),raw_mse=float(((pred-clean)**2).mean()),
        unforced_mse=float(e[mask].mean()),per_schedule=e.mean((1,2)).tolist(),
        per_schedule_unforced=[float(e[k,:,unforced[k]].mean()) for k in range(len(e))])


def main():
    assert (OUT/'pre_score_audit.json').exists(),'Numerical audit required before scoring'
    frozen=json.loads((OUT/'prediction_freeze.json').read_text())
    for p,h in frozen['files'].items():assert hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h
    manifest=json.loads((OUT/'manifest.json').read_text());worlds=[];oracle_audit=[]
    U=np.zeros((60,80,6));C=np.ones_like(U,bool);V=np.zeros_like(U)
    for k,(i,j) in enumerate(PAIRS):C[2*k:2*k+2,:,j]=False;V[2*k+1,:,i]=.2
    for w in manifest:
        sealed=np.load(OUT/w['sealed']);inp=np.load(OUT/w['test_inputs']);p=json.loads((OUT/w['parameters']).read_text())
        truth_probe=np.stack([reference(p,u,c,v) for u,c,v in zip(U,C,V)])
        oracle,oracle_sign=edge_values(truth_probe);adj=sealed['adjacency'];labels=np.array([adj[i,j] for i,j in PAIRS],bool)
        assert np.array_equal(oracle>1e-7,labels),(w['name'],oracle,labels)
        oracle_audit.append(dict(world=w['name'],max_nonedge_effect=float(oracle[~labels].max()),min_edge_effect=float(oracle[labels].min())))
        np.savez_compressed(OUT/'sealed'/f'{w["name"]}_edge_probe.npz',predictions=truth_probe,effects=oracle,signed=oracle_sign)
        forced=np.any((abs(inp['U'])>0)|inp['C'],axis=1);unforced=~forced
        rows={};budget={};ablations={};family=np.array(w['families'])
        for model in MODELS:
            saved=np.load(OUT/'predictions'/f'{w["name"]}_{model}.npz')
            r=metrics(saved['primary'],sealed['clean'],sealed['noisy'],sealed['scale'],unforced)
            strengths,signs=edge_values(saved['probe']);ap,auc=ranking(labels,strengths)
            r.update(edge_AP=ap,edge_AUROC=auc,edge_effect_RMSE=float(np.sqrt(np.mean((strengths-oracle)**2))),
                     true_edge_sign_accuracy=float(np.mean(np.sign(signs[labels])==np.sign(oracle_sign[labels]))),
                     edge_strengths=strengths.tolist(),edge_signed=signs.tolist())
            r['families']={f:dict(mse=float(np.mean(np.array(r['per_schedule'])[family==f])),
                 unforced_mse=float(np.mean(np.array(r['per_schedule_unforced'])[family==f]))) for f in sorted(set(family))}
            r['common_cause_pair']={f'{i}->{j}':dict(score=float(strengths[PAIRS.index((i,j))]),
                percentile=float(np.mean(strengths<=strengths[PAIRS.index((i,j))]))) for i,j in [(4,5),(5,4)]}
            rows[model]=r
            if 'budget800' in saved:
                b=metrics(saved['budget800'],sealed['clean'],sealed['noisy'],sealed['scale'],unforced)
                s,_=edge_values(saved['budget800_probe']);b['edge_AP'],b['edge_AUROC']=ranking(labels,s);budget[model]=b
            if model=='directed_memory':
                for label in ['memory_removed','reset_memory_at_clamp']:
                    a=metrics(saved[label],sealed['clean'],sealed['noisy'],sealed['scale'],unforced)
                    a['clamp_mse']=float(np.mean(np.array(a['per_schedule'])[family=='pulse_then_clamp']))
                    a['clamp_unforced_mse']=float(np.mean(np.array(a['per_schedule_unforced'])[family=='pulse_then_clamp']))
                    ablations[label]=a
        worlds.append(dict(name=w['name'],case=w['case'],seed=w['seed'],models=rows,budget800=budget,ablations=ablations,
                           adjacency=adj.tolist(),edge_pairs=PAIRS))
        print('SCORED',w['name'],json.dumps({m:{k:r[k] for k in ['mse','unforced_mse','edge_AP']} for m,r in rows.items()}),flush=True)
    cases={}
    for case in sorted(set(w['case'] for w in worlds)):
        subset=[w for w in worlds if w['case']==case];rows={}
        for model in MODELS:
            rows[model]={key:float(np.mean([w['models'][model][key] for w in subset])) for key in
                         ['mse','noisy_mse','raw_mse','unforced_mse','edge_AP','edge_AUROC','edge_effect_RMSE','true_edge_sign_accuracy']}
            rows[model]['mse_by_seed']=[w['models'][model]['mse'] for w in subset]
            rows[model]['edge_AP_by_seed']=[w['models'][model]['edge_AP'] for w in subset]
        comparisons={}
        for model in MODELS[1:]:
            diffs=np.array([w['models']['directed_memory']['mse']-w['models'][model]['mse'] for w in subset])
            comparisons[model]=dict(memory_wins=int((diffs<0).sum()),n_worlds=len(subset),mean_difference=float(diffs.mean()),
                relative_error_reduction_percent=100*(1-rows['directed_memory']['mse']/rows[model]['mse']))
        cases[case]=dict(models=rows,comparisons=comparisons)
    result=dict(worlds=worlds,cases=cases,oracle_edge_probe_checks=oracle_audit,
        interpretation='Small synthetic pilot. Edge AP concerns effective retained-node parent links, not hidden microscopic edges; known sensor metadata is supplied equally.')
    (OUT/'scores.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('CASE SUMMARY',json.dumps(cases,indent=2))


if __name__=='__main__':main()
