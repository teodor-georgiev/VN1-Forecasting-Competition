"""Bounded chronological foundation specialist pilot layered on the adaptive ensemble."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import vn1_adaptive_specialist_ensemble as adaptive
import vn1_high_volume_specialist as high
import vn1_weekly_intermittent as intermittent
from vn1_foundation_model_pilot import MODEL_IDS,build_predictor,predict_in_batches
from vn1_from_scratch import HORIZON,KEYS,read_sales

POLICIES=("incumbent","high_lgb25","fixed25_control","adaptive_control","raw25","anchored25","anchored50","foundation_router")

def foundation_candidates(y,control,infer,*,limit=128,batch=16):
    if limit<1 or batch<1: raise ValueError("Positive bounded pilot required")
    regime=adaptive.matrix._regimes(y)
    volume=y[:,-13:].sum(axis=1)
    groups=[]
    for g in range(4):
        idx=np.flatnonzero(regime==g)
        groups.append(idx[np.argsort(-volume[idx],kind="stable")[:limit]])
    chosen=np.sort(np.concatenate(groups))
    pure=control.copy()
    if len(chosen):
        pure[chosen]=predict_in_batches(y[chosen],infer,batch_size=batch)
    raw=control.copy()
    raw[chosen]=.75*control[chosen]+.25*pure[chosen]
    out={"raw25":raw}
    for pct in (25,50):
        anchored=control.copy()
        for idx in groups:
            if len(idx):
                m=np.zeros(len(y),dtype=bool);m[idx]=True
                w=pct/100
                p=adaptive.matrix._conserve((1-w)*control+w*pure,control,m)
                anchored[idx]=p[idx]
        out["anchored"+str(pct)]=anchored
    return out,chosen,[len(g) for g in groups]

def benchmark(data,infer,*,limit=128,batch=16):
    start=time.monotonic()
    base=adaptive.base; matrix=adaptive.matrix
    y=base._history_matrix(data);ids=data[KEYS].reset_index(drop=True)
    opts=dict(trees=160,activity_trees=100,client_cap=16)
    champ_cache={};hc={};ic={};history=[];foundation_history=[]
    scores={};details={};total={k:np.zeros(2) for k in POLICIES};wins=dict.fromkeys(POLICIES,0)
    demand=0.
    for o in (*base.TRAIN_EVAL_ORIGINS,base.HOLDOUT_ORIGIN):
        prior=base.completed_oof_origins(o)
        for t in (*prior,o):
            if t not in champ_cache:
                champ_cache[t],_=base.champion_forecast(data.iloc[:,:len(KEYS)+t],**opts)
        def control_at(t):
            c=champ_cache[t]
            r=intermittent.completed_bias_records(y,t,champ_cache)
            return matrix.persistent.candidate_forecasts(data.iloc[:,:len(KEYS)+t],c,r)[0]["group_unscaled25"] if r else c
        for t in prior:
            if t not in hc: hc[t]=high.record(y[:,:o],ids,t,control_at(t))
        c=control_at(o)
        hp,_=high.forecasts(y[:,:o],ids,c,[hc[t] for t in prior],iterations=300)
        ip,_=intermittent.forecasts(y[:,:o],ids,c,feature_cache=ic)
        experts={"incumbent":c}
        experts.update({"high_"+k:v for k,v in hp.items() if k!="incumbent"})
        experts.update({"int_"+k:v for k,v in ip.items() if k!="incumbent"})
        regime=matrix._regimes(y[:,:o])
        base_weights=adaptive.fit_router(history,o)
        # Reuse the CV-selected fixed25 ensemble baseline, with the accepted high-volume
        # model kept as a separate mandatory comparator.
        adaptive_control=adaptive.apply_router(regime,experts,base_weights)
        control=adaptive.combine(regime,experts,"high_ensemble25","int_weekly_quantile25")
        tick=time.monotonic()
        candidates,chosen,counts=foundation_candidates(y[:,:o],control,infer,limit=limit,batch=batch)
        elapsed=time.monotonic()-tick
        fp={"incumbent":control}
        for prefix in ("high_","int_"):
            fp.update({prefix+k:v for k,v in candidates.items()})
        # The router sees only earlier completed predictions from this model.
        routes=adaptive.fit_router(foundation_history,o)
        pred={"incumbent":c,"high_lgb25":hp["lgb25"],"fixed25_control":control,"adaptive_control":adaptive_control,
              **candidates,"foundation_router":adaptive.apply_router(regime,fp,routes)}
        truth=y[:,o:o+HORIZON]
        if truth.shape!=c.shape: raise ValueError("Incomplete evaluation")
        volume=float(truth.sum())
        errors={k:np.array([np.abs(p-truth).sum(),(p-truth).sum()]) for k,p in pred.items()}
        s={k:float((e[0]+abs(e[1]))/volume) for k,e in errors.items()}
        scores[str(o)]=s
        details[str(o)]={"selected_series":len(chosen),"selected_by_regime":counts,
            "inference_seconds":elapsed,"foundation_routes":routes,
            "router_training_origins":[r["origin"] for r in foundation_history],
            "components":{k:{"wape":float(e[0]/volume),"pbias":float(e[1]/volume),
                "group_abs_error":[float(np.abs(pred[k][regime==g]-truth[regime==g]).sum()) for g in range(5)]}
                for k,e in errors.items()}}
        if o!=base.HOLDOUT_ORIGIN:
            history.append(dict(origin=o,regime=regime,pred=experts,truth=truth.copy()))
            foundation_history.append(dict(origin=o,regime=regime,pred=fp,truth=truth.copy()))
            demand+=volume
            for k,e in errors.items():
                total[k]+=e
                wins[k]+=int(s[k]<min(s[k] for k in POLICIES[:4]))
        print("VN1_FOUNDATION_FOLD",o,s,flush=True)
    train={k:float((e[0]+abs(e[1]))/demand) for k,e in total.items()}
    hold=scores[str(base.HOLDOUT_ORIGIN)]
    # Select once from earlier folds, never from the later holdout.
    winner=min(POLICIES,key=train.__getitem__)
    controls=POLICIES[:4]
    accepted=winner not in controls and train[winner]<=min(train[k] for k in controls)-.001 and hold[winner]<=min(hold[k] for k in controls)-.001 and wins[winner]>=2
    return dict(training_scores=train,holdout_scores=hold,fold_scores=scores,diagnostics=details,
        training_winner=winner,accepted=bool(accepted),selected=winner if accepted else "retain_control",
        train_fold_wins=wins,series=len(y),horizon=HORIZON,limit_per_regime=limit,
        runtime_seconds=time.monotonic()-start,public_phases_used=False,
        reused_phase0_holdout_exploratory=True,pretraining_overlap_unknown=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=("chronos2-small","timesfm2.5"),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--limit",type=int,default=128,choices=(64,128))
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    import torch
    from huggingface_hub import model_info,snapshot_download
    torch.set_num_threads(2)
    repo=MODEL_IDS[args.model]
    revision=model_info(repo).sha
    if not revision: raise RuntimeError("Checkpoint revision not resolved")
    checkpoint=snapshot_download(repo,revision=revision,allow_patterns=["*.json","*.safetensors","*.bin","*.model"])
    infer=build_predictor(args.model,device="cpu",batch_size=16,checkpoint=checkpoint)
    data=read_sales(Path("Phase 0 - Sales.csv"))
    if len(data)!=15053: raise ValueError("Full catalogue required")
    receipt=benchmark(data,infer,limit=args.limit)
    receipt.update(model=args.model,checkpoint=repo,checkpoint_revision=revision,device="cpu")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(receipt,indent=2)+"\n")
    print("VN1_FOUNDATION_GROUP_RESULT="+json.dumps(receipt),flush=True)

if __name__=="__main__": main()
