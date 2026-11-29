"""Forward-only VN1 adaptive ensemble across active and intermittent regimes."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import vn1_high_volume_specialist as high
import vn1_weekly_intermittent as intermittent
from vn1_from_scratch import HORIZON, KEYS, read_sales

base=high.base
matrix=high.matrix
BLOCKS=((0,4),(4,9),(9,13))
POLICIES=("incumbent","fixed25","fixed50","fixed_high_only","fixed_int_only","adaptive")
MIN_GAIN=.001

def combine(regime,pred,high_name,int_name):
    result=pred["incumbent"].copy()
    result[regime<3]=pred[high_name][regime<3]
    result[regime==3]=pred[int_name][regime==3]
    return result

def apply_router(regime,pred,weights):
    control=pred["incumbent"]
    out=control.copy()
    for g in range(4):
        m=regime==g
        for b,(lo,hi) in enumerate(BLOCKS):
            name,w=weights.get(f"{g}:{b}",("incumbent",0.))
            if w:
                if not 0<=w<=1 or name not in pred:
                    raise ValueError("Invalid route")
                out[m,lo:hi]=(1-w)*control[m,lo:hi]+w*pred[name][m,lo:hi]
    if not np.isfinite(out).all() or (out<0).any():
        raise ValueError("Invalid routed forecast")
    return out

def fit_router(records,cutoff):
    """Coordinate descent on exact pooled VN1 numerator + small shrinkage penalty.

    Each group/lead block is disjoint. Precompute absolute/signed error deltas
    against incumbent; no labels from the origin being forecast enter fitting.
    One earlier fold permits only half-strength specialist routing.
    """
    default=("incumbent",0.)
    weights={f"{g}:{b}":default for g in range(4) for b in range(3)}
    origins=[int(r["origin"]) for r in records]
    if origins!=sorted(set(origins)) or any(o+HORIZON>cutoff for o in origins):
        raise ValueError("Router requires completed unique historical windows")
    if not records:
        return weights
    names=set(records[0]["pred"])
    if any(set(r["pred"])!=names for r in records):
        raise ValueError("Inconsistent experts")
    for r in records:
        shape=r["truth"].shape
        if shape!=(len(r["regime"]),HORIZON) or any(p.shape!=shape or not np.isfinite(p).all() or (p<0).any() for p in r["pred"].values()):
            raise ValueError("Invalid OOF arrays")
    total_abs=sum(float(np.abs(r["pred"]["incumbent"]-r["truth"]).sum()) for r in records)
    total_signed=sum(float((r["pred"]["incumbent"]-r["truth"]).sum()) for r in records)
    options={}
    strength=(.5,1.) if len(records)>=2 else (.5,)
    for g in range(4):
        prefix="high_" if g<3 else "int_"
        candidates=sorted(n for n in names if n.startswith(prefix))
        for b,(lo,hi) in enumerate(BLOCKS):
            key=f"{g}:{b}"
            blocks=[(r["pred"]["incumbent"][r["regime"]==g,lo:hi],r["truth"][r["regime"]==g,lo:hi],
                     r) for r in records]
            support=sum(len(c) for c,a,r in blocks)
            old_abs=sum(float(np.abs(c-a).sum()) for c,a,r in blocks)
            old_signed=sum(float((c-a).sum()) for c,a,r in blocks)
            opts={default:(0.,0.,0.)}
            if support>=100 and old_abs>0:
                for n in candidates:
                    for w in strength:
                        ae=se=0.
                        for c,a,r in blocks:
                            d=(1-w)*c+w*r["pred"][n][r["regime"]==g,lo:hi]-a
                            ae+=float(np.abs(d).sum())
                            se+=float(d.sum())
                        opts[(n,w)]=(ae-old_abs,se-old_signed,.002*w*old_abs)
            options[key]=opts
    # Coordinate descent with exact global bias, not independent per-group WAPE.
    penalty=0.
    for _ in range(3):
        changed=False
        for key,opts in options.items():
            previous=weights[key]
            da,ds,dp=opts[previous]
            a,s,p=total_abs-da,total_signed-ds,penalty-dp
            chosen=min(opts,key=lambda k:a+opts[k][0]+abs(s+opts[k][1])+p+opts[k][2])
            if chosen!=previous:
                weights[key]=chosen
                changed=True
            da,ds,dp=opts[chosen]
            total_abs,total_signed,penalty=a+da,s+ds,p+dp
        if not changed:
            break
    return weights

def benchmark(phase0):
    start=time.monotonic()
    y=base._history_matrix(phase0)
    ids=phase0[KEYS].reset_index(drop=True)
    champion_cache={}; high_cache={}; int_cache={}; history=[]; folds={}; details={}
    totals={k:np.zeros(2) for k in POLICIES}; wins=dict.fromkeys(POLICIES,0)
    demand=0.
    opts=dict(trees=160,activity_trees=100,client_cap=16)
    for o in (*base.TRAIN_EVAL_ORIGINS,base.HOLDOUT_ORIGIN):
        prior=base.completed_oof_origins(o)
        for t in (*prior,o):
            if t not in champion_cache:
                champion_cache[t],_=base.champion_forecast(phase0.iloc[:,:len(KEYS)+t],**opts)
        def control_at(t):
            c=champion_cache[t]
            r=intermittent.completed_bias_records(y,t,champion_cache)
            return matrix.persistent.candidate_forecasts(phase0.iloc[:,:len(KEYS)+t],c,r)[0]["group_unscaled25"] if r else c
        for t in prior:
            if t not in high_cache:
                high_cache[t]=high.record(y[:,:o],ids,t,control_at(t))
        c=control_at(o)
        hp,hm=high.forecasts(y[:,:o],ids,c,[high_cache[t] for t in prior],iterations=300)
        ip,im=intermittent.forecasts(y[:,:o],ids,c,feature_cache=int_cache)
        experts={"incumbent":c}
        experts.update({"high_"+k:v for k,v in hp.items() if k!="incumbent"})
        experts.update({"int_"+k:v for k,v in ip.items() if k!="incumbent"})
        regime=matrix._regimes(y[:,:o])
        weights=fit_router(history,o)
        pred={"incumbent":c,
              "fixed25":combine(regime,experts,"high_ensemble25","int_weekly_quantile25"),
              "fixed50":combine(regime,experts,"high_ensemble50","int_weekly_quantile50"),
              "fixed_high_only":hp["ensemble25"],
              "fixed_int_only":ip["weekly_quantile50"],
              "adaptive":apply_router(regime,experts,weights)}
        # Evaluate only after router weights are fixed. Store predictions for next cutoff.
        truth=y[:,o:o+HORIZON]
        if truth.shape!=c.shape: raise ValueError("Incomplete evaluation")
        volume=float(truth.sum())
        errors={k:np.array([np.abs(p-truth).sum(),(p-truth).sum()]) for k,p in pred.items()}
        scores={k:float((e[0]+abs(e[1]))/volume) for k,e in errors.items()}
        folds[str(o)]=scores
        details[str(o)]={"router_training_origins":[r["origin"] for r in history],"routes":weights,
            "high":hm,"intermittent":im,"regime_counts":np.bincount(regime,minlength=5).tolist(),
            "components":{k:{"wape":float(e[0]/volume),"pbias":float(e[1]/volume),
                "regime_absolute_errors":[float(np.abs(pred[k][regime==g]-truth[regime==g]).sum()) for g in range(5)]}
                for k,e in errors.items()}}
        if o!=base.HOLDOUT_ORIGIN:
            history.append(dict(origin=o,regime=regime,pred=experts,truth=truth.copy()))
            demand+=volume
            for k,e in errors.items():
                totals[k]+=e
                wins[k]+=int(scores[k]<scores["incumbent"])
        print("VN1_ADAPTIVE_FOLD",o,scores,flush=True)
    train={k:float((e[0]+abs(e[1]))/demand) for k,e in totals.items()}
    hold=folds[str(base.HOLDOUT_ORIGIN)]
    winner=min(POLICIES,key=train.__getitem__)
    accepted=winner!="incumbent" and train[winner]<=train["incumbent"]-MIN_GAIN and hold[winner]<=hold["incumbent"]-MIN_GAIN and wins[winner]>=2
    return dict(series=len(y),horizon=HORIZON,training_scores=train,holdout_scores=hold,fold_scores=folds,
        diagnostics=details,train_fold_wins=wins,training_winner=winner,accepted=bool(accepted),
        selected=winner if accepted else "incumbent",runtime_seconds=time.monotonic()-start,
        champion_forecast_calls=len(champion_cache),public_phases_used=False,
        reused_phase0_holdout_exploratory=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,default=Path("."))
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    data=read_sales(args.data_dir/"Phase 0 - Sales.csv")
    if len(data)!=15053: raise ValueError("Full catalogue required")
    result=benchmark(data)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print("VN1_ADAPTIVE_RESULT="+json.dumps(result),flush=True)
