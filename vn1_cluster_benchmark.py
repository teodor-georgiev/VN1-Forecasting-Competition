"""Shared-fold cluster experiment; original joint workflow remains unchanged."""
import hashlib
import time
import numpy as np
from vn1_from_scratch import KEYS,HORIZON
from vn1_joint_foundation_ensemble import (
    adaptive, high, intermittent, POLICIES, MIN_GAIN, LIMIT, REVISIONS,
    BLOCKS, WEEKLY, selected, read_cache, foundation_experts, fit, apply,
)

def benchmark(data,root,*,cluster):
    controls=POLICIES
    policies=POLICIES+tuple(cluster.candidates)
    start=time.monotonic()
    base=adaptive.base;matrix=adaptive.matrix
    y=base._history_matrix(data);ids=data[KEYS].reset_index(drop=True)
    opts=dict(trees=160,activity_trees=100,client_cap=16)
    champ_cache={};hc={};ic={};old_history=[];ml_history=[];joint_history=[]
    scores={};details={};total={k:np.zeros(2) for k in policies};wins=dict.fromkeys(policies,0)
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
        c=control_at(o);past=y[:,:o]
        hp,_=high.forecasts(past,ids,c,[hc[t] for t in prior],iterations=300)
        ip,_=intermittent.forecasts(past,ids,c,feature_cache=ic)
        experts={"incumbent":c}
        experts.update({"high_"+k:v for k,v in hp.items() if k!="incumbent"})
        experts.update({"int_"+k:v for k,v in ip.items() if k!="incumbent"})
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
        pred=dict(incumbent=c,high_lgb25=hp["lgb25"],fixed25=fixed,old_adaptive=old,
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
    return dict(training_scores=train,holdout_scores=hold,fold_scores=scores,diagnostics=details,
        training_winner=winner,accepted=bool(accepted),selected=winner if accepted else "retain_control",
        train_fold_wins=wins,series=len(y),horizon=HORIZON,limit_per_regime=LIMIT,
        model_revisions=REVISIONS,runtime_seconds=time.monotonic()-start,public_phases_used=False,
        reused_phase0_holdout_exploratory=True,pretraining_overlap_unknown=True)
