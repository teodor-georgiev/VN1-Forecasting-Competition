"""Shared-fold cluster experiment; original joint workflow remains unchanged."""
import hashlib
import json
import argparse
from pathlib import Path
import time
import numpy as np
from vn1_from_scratch import KEYS,HORIZON
from vn1_joint_foundation_ensemble import (
    adaptive, high, intermittent, POLICIES, MIN_GAIN, LIMIT, REVISIONS,
    BLOCKS, WEEKLY, selected, read_cache, foundation_experts, fit, apply,
)

def benchmark(data,root,*,cluster,ml_root):
    controls=POLICIES
    policies=POLICIES+tuple(cluster.candidates)
    start=time.monotonic()
    base=adaptive.base;matrix=adaptive.matrix
    y=base._history_matrix(data);ids=data[KEYS].reset_index(drop=True)
    from vn1_ml_forecast_cache import ForecastCache,producer_identity
    manifest=json.loads((ml_root/"manifest.json").read_text())
    producer=producer_identity()
    if manifest["producer"]!=producer: raise ValueError("Producer environment or source mismatch")
    if manifest["origins"]!=list((*base.TRAIN_EVAL_ORIGINS,base.HOLDOUT_ORIGIN)):
        raise ValueError("Incomplete origin manifest")
    cache=ForecastCache(ml_root,producer,build=False)
    old_history=[];ml_history=[];joint_history=[]
    scores={};details={};total={k:np.zeros(2) for k in policies};wins=dict.fromkeys(policies,0)
    demand=0.
    for o in (*base.TRAIN_EVAL_ORIGINS,base.HOLDOUT_ORIGIN):
        past=y[:,:o]
        experts=cache.get(data,o)
        if cache.receipts[str(o)]!=manifest["cache"]["folds"][str(o)]:
            raise ValueError("Forecast artifact manifest mismatch")
        expected={"incumbent"}|{"high_"+k for k in high.POLICIES if k!="incumbent"}|{"int_"+k for k in intermittent.POLICIES if k!="incumbent"}
        if set(experts)!=expected: raise ValueError("Incomplete expert catalogue")
        c=experts["incumbent"]
        regime=matrix._regimes(past)
        fixed=adaptive.combine(regime,experts,"high_ensemble25","int_weekly_quantile25")
        old=adaptive.apply_router(regime,experts,adaptive.fit_router(old_history,o))
        # All new routes start from the accepted fixed25 combination.
        ml={**experts,"incumbent":fixed}
        ix=selected(past)
        paths={m:root/m/f"{o}.npz" for m in REVISIONS}
        f={m:read_cache(path,ids,past,o,ix,m) for m,path in paths.items()}
        fe=foundation_experts(regime,fixed,ix,f["chronos2-small"],f["timesfm2.5"])
        joint=dict(ml)
        for prefix in ("high_","int_"):
            joint.update({prefix+k:v for k,v in fe.items()})
        mlb=fit(ml_history,o,BLOCKS);jb=fit(joint_history,o,BLOCKS)
        mlblock=apply(regime,ml,mlb,BLOCKS);jblock=apply(regime,joint,jb,BLOCKS)
        mlw=fit(ml_history,o,WEEKLY);jw=fit(joint_history,o,WEEKLY)
        weekly_ready=len(ml_history)>=2
        pred=dict(incumbent=c,high_lgb25=experts["high_lgb25"],fixed25=fixed,old_adaptive=old,
            ml_block=mlblock,ml_weekly=apply(regime,ml,mlw,WEEKLY) if weekly_ready else mlblock,
            joint_fixed25=fe["joint50_anchored25"],joint_block=jblock,
            joint_weekly=apply(regime,joint,jw,WEEKLY) if weekly_ready else jblock)
        if cluster is not None:
            pred.update(cluster.predict(past,joint,o))
        truth=y[:,o:o+HORIZON]
        if truth.shape!=c.shape: raise ValueError("Incomplete evaluation")
        volume=float(truth.sum())
        errors={k:np.array([np.abs(p-truth).sum(),(p-truth).sum()]) for k,p in pred.items()}
        score={k:float((e[0]+abs(e[1]))/volume) for k,e in errors.items()}
        scores[str(o)]=score
        details[str(o)]=dict(selected_series=len(ix),weekly_ready=weekly_ready,
            cache_sha256={m:hashlib.sha256(p.read_bytes()).hexdigest() for m,p in paths.items()},
            router_training_origins=[r["origin"] for r in joint_history],
            ml_block_routes=mlb,ml_weekly_routes=mlw,joint_block_routes=jb,joint_weekly_routes=jw,
            components={k:dict(wape=float(e[0]/volume),pbias=float(e[1]/volume),
                horizon_wape=[float(np.abs(pred[k][:,j]-truth[:,j]).sum()/max(1.,truth[:,j].sum())) for j in range(HORIZON)])
                for k,e in errors.items()})
        if o!=base.HOLDOUT_ORIGIN:
            for hist,ex in ((old_history,experts),(ml_history,ml),(joint_history,joint)):
                hist.append(dict(origin=o,regime=regime,pred=ex,truth=truth.copy()))
            if cluster is not None: cluster.observe(o,truth)
            demand+=volume
            for k,e in errors.items():
                total[k]+=e;wins[k]+=int(score[k]<min(score[x] for x in controls))
        print("VN1_JOINT_FOLD",o,score,flush=True)
    train={k:float((e[0]+abs(e[1]))/demand) for k,e in total.items()}
    hold=scores[str(base.HOLDOUT_ORIGIN)]
    winner=min(policies,key=train.__getitem__)
    accepted=winner not in controls and train[winner]<=min(train[k] for k in controls)-MIN_GAIN and hold[winner]<=min(hold[k] for k in controls)-MIN_GAIN and wins[winner]>=2
    cache_report=cache.report()
    if cache_report["builds"] or cache_report["hits"]!=len((*base.TRAIN_EVAL_ORIGINS,base.HOLDOUT_ORIGIN)):
        raise ValueError("Expected complete zero-fit replay")
    return dict(ml_cache=cache_report,model_fit_calls=0,training_scores=train,holdout_scores=hold,fold_scores=scores,diagnostics=details,
        training_winner=winner,accepted=bool(accepted),selected=winner if accepted else "retain_control",
        train_fold_wins=wins,series=len(y),horizon=HORIZON,limit_per_regime=LIMIT,
        model_revisions=REVISIONS,runtime_seconds=time.monotonic()-start,public_phases_used=False,
        reused_phase0_holdout_exploratory=True,pretraining_overlap_unknown=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--ml-cache",type=Path,required=True)
    parser.add_argument("--cache-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fast",action="store_true")
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    from vn1_from_scratch import read_sales
    from vn1_soft_gmm import SoftLane,apply_gate
    from vn1_soft_gmm_fast import FastLane
    from unittest.mock import patch
    data=read_sales(Path("Phase 0 - Sales.csv"))
    if len(data)!=15053: raise ValueError("Full catalogue required")
    lane=FastLane() if args.fast else SoftLane()
    # Prevent any accidental fitting in warm mode, even if future changes
    # introduce a hidden fallback inside the router.
    with patch.object(adaptive.base,"champion_forecast",side_effect=AssertionError("warm mode champion fit")), \
         patch.object(high,"forecasts",side_effect=AssertionError("warm mode high-volume fit")), \
         patch.object(intermittent,"forecasts",side_effect=AssertionError("warm mode intermittent fit")):
        result=apply_gate(benchmark(data,args.cache_dir,cluster=lane,ml_root=args.ml_cache))
    result["cluster_diagnostics"]=lane.diagnostics
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    receipt={k:v for k,v in result.items() if k not in ("diagnostics","cluster_diagnostics","ml_cache")}
    receipt["ml_cache"]={k:v for k,v in result["ml_cache"].items() if k!="folds"}
    print("VN1_WARM_RESULT="+json.dumps(receipt),flush=True)
if __name__=="__main__": main()
