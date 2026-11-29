"""High-volume VN1 specialist: weighted relative residual models with causal change features."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
import vn1_weekly_intermittent as intermittent
from vn1_from_scratch import HORIZON, KEYS, read_sales

matrix=intermittent.matrix
base=matrix.base
POLICIES=("incumbent","lgb25","lgb50","cat25","cat50","ensemble25","ensemble50","ensemble25_free")

def eligible(y):
    return base._active_mask(y)

def design(y,ids,control,mask):
    if control.shape!=(len(y),HORIZON) or not np.isfinite(control).all() or (control<0).any():
        raise ValueError("Invalid control")
    x=intermittent.features(y,ids,mask)
    a=y[mask]
    recent=a[:,-13:].mean(axis=1)
    scale=np.maximum(2.,recent)
    for k in (4,8,13,26):
        now=a[:,-k:].mean(axis=1)
        previous=a[:,-2*k:-k].mean(axis=1)
        x[f"change{k}"]=np.repeat((now+1)/(previous+1),HORIZON)
        x[f"shift{k}"]=np.repeat((now-previous)/scale,HORIZON)
    x["annual_level_ratio"]=np.repeat((recent+1)/(a[:,-65:-52].mean(axis=1)+1),HORIZON)
    x["annual_relative"]=x["annual"].to_numpy()/np.repeat(scale,HORIZON)
    x["champion_relative"]=control[mask].reshape(-1)/np.repeat(scale,HORIZON)
    x["champion_absolute"]=control[mask].reshape(-1)
    x["scale"]=np.repeat(scale,HORIZON)
    x["regime"]=np.repeat(base._regimes(y)[mask],HORIZON)
    if not np.isfinite(x.to_numpy()).all(): raise ValueError("Nonfinite features")
    return x

def record(y,ids,origin,control):
    if origin<65 or origin+HORIZON>y.shape[1]:
        raise ValueError("Need completed OOF labels")
    past=y[:,:origin]
    m=eligible(past)
    x=design(past,ids,control,m)
    target=(y[m,origin:origin+HORIZON]-control[m]).reshape(-1)
    scale=x["scale"].to_numpy()
    return dict(origin=origin,X=x,target=target/scale,weight=scale)

def forecasts(y,ids,control,records,*,iterations=300):
    start=time.monotonic()
    m=eligible(y)
    if any(r["origin"]+HORIZON>y.shape[1] for r in records):
        raise ValueError("Incomplete OOF labels")
    if not m.any() or not records or sum(len(r["target"]) for r in records)<100:
        return {k:control.copy() for k in POLICIES},{"training_rows":0}
    X=pd.concat([r["X"] for r in records],ignore_index=True)
    target=np.concatenate([r["target"] for r in records])
    weight=np.concatenate([r["weight"] for r in records])
    # Relative L1 residual multiplied by scale: same unit-level absolute error,
    # with capped weight to prevent a handful of extreme SKUs dominating training.
    weight=np.minimum(weight,np.quantile(weight,.99))
    weight=weight/weight.mean()
    test=design(y,ids,control,m)
    scale=test["scale"].to_numpy()
    feature_seconds=time.monotonic()-start
    tick=time.monotonic()
    lg=lgb.LGBMRegressor(objective="regression_l1",n_estimators=iterations,
          num_leaves=31,learning_rate=.05,min_child_samples=80,reg_lambda=4,
          max_bin=127,n_jobs=2,random_state=2026,verbosity=-1)
    lg.fit(X,target,sample_weight=weight)
    lgb_seconds=time.monotonic()-tick
    tick=time.monotonic()
    cat=CatBoostRegressor(loss_function="MAE",iterations=iterations,depth=5,
            learning_rate=.05,l2_leaf_reg=5,thread_count=2,random_seed=2026,
            verbose=False,allow_writing_files=False)
    cat.fit(X,target,sample_weight=weight)
    cat_seconds=time.monotonic()-tick
    def corrected(values):
        pred=control.copy()
        adjustment=np.clip(values,-2,2)*scale
        pred[m]=np.maximum(0,control[m]+adjustment.reshape(-1,HORIZON))
        return pred
    l=corrected(lg.predict(test)); c=corrected(cat.predict(test))
    mix=.5*l+.5*c
    mix[~m]=control[~m]
    out={"incumbent":control.copy()}
    for name,p in (("lgb",l),("cat",c),("ensemble",mix)):
        for pct in (25,50):
            w=pct/100
            out[f"{name}{pct}"]=matrix._conserve((1-w)*control+w*p,control,m)
    free=control.copy()
    free[m]=.75*control[m]+.25*mix[m]
    out["ensemble25_free"]=free
    if tuple(out)!=POLICIES: raise AssertionError("Unexpected policies")
    for p in out.values():
        if not np.isfinite(p).all() or (p<0).any() or not np.array_equal(p[~m],control[~m]):
            raise ValueError("Invalid specialist forecast")
    return out,dict(training_rows=len(X),features=len(X.columns),eligible=int(m.sum()),
        training_origins=[r["origin"] for r in records],iterations=iterations,
        timing_seconds=dict(features=feature_seconds,lgb_fit=lgb_seconds,cat_fit=cat_seconds,
          total=time.monotonic()-start))

def benchmark(phase0,iterations=300):
    start=time.monotonic()
    y=base._history_matrix(phase0)
    ids=phase0[KEYS].reset_index(drop=True)
    champion_cache={}; record_cache={}; folds={}; details={}
    totals={k:np.zeros(2) for k in POLICIES}
    wins=dict.fromkeys(POLICIES,0)
    demand=0.
    opts=dict(trees=160,activity_trees=100,client_cap=16)
    for o in (*base.TRAIN_EVAL_ORIGINS,base.HOLDOUT_ORIGIN):
        past=phase0.iloc[:,:len(KEYS)+o]
        prior=base.completed_oof_origins(o)
        for t in (*prior,o):
            if t not in champion_cache:
                champion_cache[t],_=base.champion_forecast(phase0.iloc[:,:len(KEYS)+t],**opts)
        # Build the same PR21 control at each available historical origin.
        # Earliest origin has no completed bias record; use original champion there.
        def control_at(t):
            c=champion_cache[t]
            p=phase0.iloc[:,:len(KEYS)+t]
            r=intermittent.completed_bias_records(y,t,champion_cache)
            return matrix.persistent.candidate_forecasts(p,c,r)[0]["group_unscaled25"] if r else c
        for t in prior:
            if t not in record_cache:
                record_cache[t]=record(y[:,:o],ids,t,control_at(t))
        control=control_at(o)
        preds,meta=forecasts(y[:,:o],ids,control,[record_cache[t] for t in prior],iterations=iterations)
        truth=y[:,o:o+HORIZON]
        m=eligible(y[:,:o])
        volume=float(truth.sum())
        errors={k:np.array([np.abs(p-truth).sum(),(p-truth).sum()]) for k,p in preds.items()}
        scores={k:float((e[0]+abs(e[1]))/volume) for k,e in errors.items()}
        folds[str(o)]=scores
        details[str(o)]={**meta,"components":{k:{"wape":float(e[0]/volume),
            "pbias":float(e[1]/volume),"high_volume_abs_error":float(np.abs(preds[k][m]-truth[m]).sum())}
            for k,e in errors.items()}}
        if o!=base.HOLDOUT_ORIGIN:
            demand+=volume
            for k,e in errors.items():
                totals[k]+=e
                wins[k]+=int(scores[k]<scores["incumbent"])
        print("VN1_HIGH_VOLUME_FOLD",o,scores,flush=True)
    train={k:float((e[0]+abs(e[1]))/demand) for k,e in totals.items()}
    hold=folds[str(base.HOLDOUT_ORIGIN)]
    winner=min(POLICIES,key=train.__getitem__)
    accepted=winner!="incumbent" and train[winner]<=train["incumbent"]-.001 and hold[winner]<=hold["incumbent"]-.001 and wins[winner]>=2
    return dict(series=len(y),horizon=HORIZON,fold_scores=folds,training_scores=train,holdout_scores=hold,
                diagnostics=details,train_fold_wins=wins,training_winner=winner,accepted=bool(accepted),
                selected=winner if accepted else "incumbent",runtime_seconds=time.monotonic()-start,
                champion_forecast_calls=len(champion_cache),public_phases_used=False,
                reused_phase0_holdout_exploratory=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,default=Path("."))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--iterations",type=int,choices=(100,300),default=300)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    data=read_sales(args.data_dir/"Phase 0 - Sales.csv")
    if len(data)!=15053: raise ValueError("Full catalogue required")
    result=benchmark(data,args.iterations)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print("VN1_HIGH_VOLUME_RESULT="+json.dumps(result),flush=True)
