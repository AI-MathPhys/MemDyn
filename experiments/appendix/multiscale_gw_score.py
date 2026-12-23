"""Evaluate held-out paired effects and controlled source identification after shutoff."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

from mixed_memory_data import PAIRS, digest, dump
from mixed_memory_score import contrasts
from multiscale_gw_data import OUT, DESIGN

CLASSES=("fast","slow","biphasic")


def top_credit(values,index,largest):
    optimal=np.max(values) if largest else np.min(values)
    tied=values==optimal
    return float(tied[index]/tied.sum())


def source_scores(predicted,oracle,parent,kinds):
    # Four histories, thirty candidate links, thirty post-release times.
    strength=np.sqrt(np.mean(predicted**2,axis=(0,2)))
    labels=np.array([parent[j]==i for i,j in PAIRS])
    support=[PAIRS.index((int(i),j)) for j,i in enumerate(parent)]
    assert len(support)==6
    attribution=[]
    for j,truth in enumerate(support):
        candidates=[k for k,(_,target) in enumerate(PAIRS) if target==j]
        index=candidates.index(truth)
        distances=np.mean((predicted[:,candidates,:]-oracle[:,truth:truth+1,:])**2,axis=(0,2))
        source_credit=top_credit(strength[candidates],index,True)
        waveform_credit=top_credit(distances,index,False)
        truth_wave=oracle[:,truth,:]
        predicted_wave=predicted[:,truth,:]
        early=slice(0,4)
        late=slice(14,25)
        true_signs=np.sign(np.stack([truth_wave[:,early].mean(axis=1),truth_wave[:,late].mean(axis=1)]))
        fit_signs=np.sign(np.stack([predicted_wave[:,early].mean(axis=1),predicted_wave[:,late].mean(axis=1)]))
        attribution.append(dict(target=j,source=int(parent[j]),kind=CLASSES[kinds[j]],
            top1=source_credit,waveform_id=waveform_credit,
            fitted_source=int(PAIRS[candidates[int(np.argmax(strength[candidates]))]][0]),
            closest_source=int(PAIRS[candidates[int(np.argmin(distances))]][0]),
            truth_reversal=float(np.mean(true_signs[0]*true_signs[1]<0)),
            both_window_signs=float(np.all(fit_signs==true_signs,axis=0).mean())))
    result=dict(delayed_ap=float(average_precision_score(labels,strength)),
                top1=float(np.mean([r["top1"] for r in attribution])),
                waveform_id=float(np.mean([r["waveform_id"] for r in attribution])),
                tail_error=float(np.sum((predicted[:,support]-oracle[:,support])**2)/np.sum(oracle[:,support]**2)),
                reversal=float(np.mean([r["both_window_signs"] for r in attribution if r["kind"]=="biphasic"])))
    by_type={}
    for k,name in enumerate(CLASSES):
        cols=np.array(support)[kinds==k]
        actual=oracle[:,cols]
        rows=[r for r in attribution if r["kind"]==name]
        by_type[name]=dict(error=float(np.sum((predicted[:,cols]-actual)**2)/np.sum(actual**2)),
                           top1=float(np.mean([r["top1"] for r in rows])),
                           waveform_id=float(np.mean([r["waveform_id"] for r in rows])))
    return result,by_type,attribution


def main():
    for file,folder in (("data_freeze.json",OUT),("fit_freeze.json",OUT/"fits"),("prediction_freeze.json",OUT/"predictions")):
        for path,expected in json.loads((OUT/file).read_text()).items():
            assert digest(folder/path)==expected
    worlds=[]
    for seed in DESIGN["seeds"]:
        with np.load(OUT/"truth"/f"{seed}.npz") as archive:
            truth=dict(archive)
        with np.load(OUT/"source"/f"{seed}.npz") as archive:
            scale=archive["scale"]
        with np.load(OUT/"inputs"/f"{seed}.npz") as archive:
            unforced=~np.any((archive["U"]!=0)|archive["C"],axis=1)
            family=archive["families"]
        oracle=np.stack([contrasts(a,True) for a in truth["oracle"]])
        parent=truth["parent"]
        kinds=truth["kinds"]
        labels=np.array([parent[j]==i for i,j in PAIRS])
        for phase in oracle:
            np.testing.assert_array_equal(np.sqrt((phase**2).mean(axis=1))>1e-7,labels)
        _,_,oracle_sources=source_scores(oracle,oracle,parent,kinds)
        assert all(r["top1"]==1 and r["waveform_id"]==1 for r in oracle_sources)
        rows=[r for r in oracle_sources if r["kind"]=="biphasic"]
        assert all(r["truth_reversal"]==1 for r in rows),rows
        w=dict(seed=seed,refinement=float(truth["refinement"]),models={})
        for model in DESIGN["models"]:
            with np.load(OUT/"predictions"/f"{model}_{seed}.npz") as archive:
                future=archive["future"]
                predicted=np.stack([contrasts(a,True) for a in archive["after"]])
            effect=(future[:,0]-future[:,1])-(truth["clean"]-truth["control"])
            effect_error=(effect/scale)**2
            mask=np.broadcast_to(unforced[:,None,:],effect_error.shape)
            core,types,assign=source_scores(predicted,oracle,parent,kinds)
            core.update(unforced_effect_mse=float(effect_error[mask].mean()),effect_mse=float(effect_error.mean()),
                        forecast_mse=float(np.mean(((future[:,0]-truth["clean"])/scale)**2)),
                        noisy_forecast_mse=float(np.mean(((future[:,0]-truth["noisy"])/scale)**2)),
                        noisy_unforced_effect_mse=float(np.mean(((((future[:,0]-future[:,1])-(truth["noisy"]-truth["noisy0"]))/scale)**2)[mask])))
            w["models"][model]=dict(metrics=core,classes=types,sources=assign,families={f:float(effect_error[mask&(family==f)[:,None,None]].mean()) for f in np.unique(family)})
        worlds.append(w)
    means={model:{k:float(np.mean([w["models"][model]["metrics"][k] for w in worlds])) for k in core} for model in DESIGN["models"]}
    classes={model:{c:{k:float(np.mean([w["models"][model]["classes"][c][k] for w in worlds])) for k in types[c]} for c in CLASSES} for model in DESIGN["models"]}
    dump(OUT/"scores.json",dict(means=means,classes=classes,worlds=worlds,scorer=digest(Path(__file__))))
    print(json.dumps(means,indent=1))


if __name__=="__main__":
    main()

