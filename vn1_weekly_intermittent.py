"""Weekly intermittent demand specialist: causal occurrence, size and quantile models."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import vn1_residual_regime_matrix as matrix
from vn1_from_scratch import HORIZON, KEYS, read_sales

POLICIES = ("incumbent", "old_intermittent25", "tsb50", "weekly_mean25",
            "weekly_mean50", "weekly_quantile25", "weekly_quantile50", "weekly_free25",
            "weekly_mean25_300", "weekly_mean50_300", "weekly_quantile25_300",
            "weekly_quantile50_300")
PARAMS = dict(n_estimators=300, learning_rate=.05, num_leaves=15,
              min_child_samples=80, reg_lambda=4., max_bin=127,
              n_jobs=2, random_state=2026, verbosity=-1)

def eligible(y):
    # Protect dense and genuinely dormant series; use only known history.
    return (matrix._regimes(y) == 3)

def features(y, ids, mask):
    """One row per selected series and lead; never reads beyond the cutoff."""
    z = y[mask]
    n, t = z.shape
    out = {}
    for w in (4, 8, 13, 26, 52):
        a = z[:, -w:]
        count = (a > 0).sum(axis=1)
        mean = a.mean(axis=1)
        size = np.divide(a.sum(axis=1), count, out=np.zeros(n), where=count>0)
        second = np.divide((a*a).sum(axis=1), count, out=np.zeros(n), where=count>0)
        out.update({f"mean{w}":mean, f"freq{w}":count/a.shape[1],
                    f"size{w}":size, f"std{w}":a.std(axis=1),
                    f"cv2_{w}":np.maximum(0, second-size*size)/(size*size+1e-8),
                    f"adi{w}":a.shape[1]/np.maximum(1,count)})
    present = z > 0
    out["recency"] = np.where(present.any(axis=1), np.argmax(present[:,::-1],axis=1),t)
    for lag in (1,2,3,4,8,13,26,52):
        out[f"lag{lag}"] = z[:,-lag]
    for k in ("Client","Warehouse","Product"):
        # Frequency encoded IDs are not future features; categories encoded fold locally.
        out[k+"_frequency"] = ids.groupby(k)[k].transform("size").to_numpy()[mask]
        group = pd.Series(y[:,-13:].mean(axis=1)).groupby(ids[k].reset_index(drop=True)).transform("mean")
        out[k+"_recent"] = group.to_numpy()[mask]
    f = pd.DataFrame({k:np.repeat(v,HORIZON) for k,v in out.items()})
    f["lead"] = np.tile(np.arange(1,HORIZON+1),n)
    f["annual"] = z[:,-52:-52+HORIZON].reshape(-1)
    f["annual2"] = (z[:,-104:-104+HORIZON].reshape(-1) if t>=104 else 0.)
    return f

def training_examples(y, ids, *, cache=None):
    xx, yy, used = [], [], []
    # Nonoverlapping targets; last origin must have all 13 labels observed.
    for o in range(52, y.shape[1]-HORIZON+1, HORIZON):
        if cache is not None and o in cache:
            block = cache[o]
        else:
            m = eligible(y[:,:o])
            block = (features(y[:,:o],ids,m), y[m,o:o+HORIZON].reshape(-1)) if m.any() else None
            if cache is not None:
                cache[o] = block
        if block is not None:
            xx.append(block[0])
            yy.append(block[1])
            used.append(o)
    if not xx:
        return None, np.empty(0), used
    return pd.concat(xx,ignore_index=True), np.concatenate(yy), used

def forecasts(y, ids, control, *, feature_cache=None):
    start = time.monotonic()
    timing = {}
    mask = eligible(y)
    result = {"incumbent": control.copy()}
    old = matrix._experts(y)[2]
    result["old_intermittent25"] = matrix._conserve(.75*control+.25*old,control,mask)
    if not mask.any():
        return {k:control.copy() for k in POLICIES}, {"eligible":0,"origins":[]}
    p = np.zeros(len(y))
    size = np.zeros(len(y))
    for a in y[:,-52:].T:
        hit = a>0
        p = .9*p+.1*hit
        size = np.where(hit,np.where(size>0,.9*size+.1*a,a),size)
    tsb = np.repeat((p*size)[:,None], HORIZON, axis=1)
    result["tsb50"] = matrix._conserve(.5*control+.5*tsb,control,mask)
    X, target, origins = training_examples(y,ids,cache=feature_cache)
    if X is None or len(target)<100 or np.unique(target>0).size<2:
        for k in POLICIES[3:]:
            result[k]=control.copy()
        return result, {"eligible":int(mask.sum()),"origins":origins,"fallback":True}
    test = features(y,ids,mask)
    timing["features"] = time.monotonic()-start
    tick = time.monotonic()
    occurrence = lgb.LGBMClassifier(**PARAMS).fit(X,target>0)
    timing["occurrence_fit"] = time.monotonic()-tick
    tick = time.monotonic()
    positive = target>0
    amount = lgb.LGBMRegressor(objective="gamma",**PARAMS).fit(X.loc[positive],target[positive])
    timing["amount_fit"] = time.monotonic()-tick
    tick = time.monotonic()
    quantile = lgb.LGBMRegressor(objective="quantile",alpha=.7,**PARAMS).fit(X,target)
    timing["quantile_fit"] = time.monotonic()-tick
    tick = time.monotonic()
    # LightGBM boosting prefixes are identical with fixed parameters and no early stopping.
    # Fit once per model/fold, reuse both prefixes on exactly the same features.
    for budget in (100, 300):
        suffix = "" if budget == 100 else "_300"
        prob = occurrence.predict_proba(test,num_iteration=budget)[:,1]
        conditional = np.maximum(0,amount.predict(test,num_iteration=budget))
        mean = control.copy()
        q = control.copy()
        mean[mask] = (prob*conditional).reshape(-1,HORIZON)
        q[mask] = np.maximum(0,quantile.predict(test,num_iteration=budget)).reshape(-1,HORIZON)
        for name,pred,w in (("weekly_mean25",mean,.25),("weekly_mean50",mean,.5),
                            ("weekly_quantile25",q,.25),("weekly_quantile50",q,.5)):
            result[name+suffix] = matrix._conserve((1-w)*control+w*pred,control,mask)
        if budget == 100:
            result["weekly_free25"] = .75*control+.25*mean
    for v in result.values():
        if not np.isfinite(v).all() or (v<0).any() or not np.array_equal(v[~mask],control[~mask]):
            # Blend of identical floats may differ by rounding; preserve exact non-eligible identity.
            v[~mask]=control[~mask]
            if not np.isfinite(v).all() or (v<0).any():
                raise ValueError("Invalid forecast")
    return result, {"eligible":int(mask.sum()),"origins":origins,"samples":len(target),
                    "features":len(X.columns),"positive_samples":int(positive.sum()),
                    "requested_iterations":[100,300],
                    "timing_seconds":{**timing,"predict_and_blend":time.monotonic()-tick},
                    "actual_iterations":{k:int(m.booster_.current_iteration()) for k,m in
                        (("occurrence",occurrence),("amount",amount),("quantile",quantile))}}

def completed_bias_records(y, cutoff, forecasts):
    """Reuse only prior forecasts with fully observed labels; no residual-model features."""
    return [{"origin":o,"champion":forecasts[o],"truth":y[:,o:o+HORIZON].copy()}
            for o in matrix.base.completed_oof_origins(cutoff)]

def benchmark(phase0):
    start=time.monotonic()
    base=matrix.base
    y=base._history_matrix(phase0)
    ids=phase0[KEYS].reset_index(drop=True)
    champion_cache, feature_cache, folds, details = {}, {}, {}, {}
    champion_calls = 0
    pool={k:np.zeros(2) for k in POLICIES}
    wins=dict.fromkeys(POLICIES,0)
    volume=0.
    for o in (*base.TRAIN_EVAL_ORIGINS,base.HOLDOUT_ORIGIN):
        past=phase0.iloc[:,:len(KEYS)+o].copy()
        opts=dict(trees=160,activity_trees=100,client_cap=16)
        tick = time.monotonic()
        for prior in (*base.completed_oof_origins(o),o):
            if prior not in champion_cache:
                champion_cache[prior],_ = base.champion_forecast(
                    phase0.iloc[:,:len(KEYS)+prior].copy(),**opts)
                champion_calls += 1
        records=completed_bias_records(y,o,champion_cache)
        control=matrix.persistent.candidate_forecasts(past,champion_cache[o],records)[0]["group_unscaled25"]
        champion_seconds = time.monotonic()-tick
        pred,meta=forecasts(y[:,:o],ids,control,feature_cache=feature_cache)
        meta["champion_seconds"] = champion_seconds
        meta["cached_training_origins"] = len(feature_cache)
        truth=y[:,o:o+HORIZON]
        denom=float(truth.sum())
        m=eligible(y[:,:o])
        errors={k:np.array([np.abs(v-truth).sum(),(v-truth).sum()]) for k,v in pred.items()}
        scores={k:float((v[0]+abs(v[1]))/denom) for k,v in errors.items()}
        folds[str(o)]=scores
        details[str(o)]={**meta,"eligible_actual_units":float(truth[m].sum()),
            "components":{k:{"wape":float(v[0]/denom),"pbias":float(v[1]/denom),
            "eligible_absolute_error":float(np.abs(pred[k][m]-truth[m]).sum())} for k,v in errors.items()}}
        if o!=base.HOLDOUT_ORIGIN:
            volume+=denom
            for k,v in errors.items():
                pool[k]+=v
                wins[k]+=int(scores[k]<scores["incumbent"])
        print("VN1_WEEKLY_FOLD",o,scores,flush=True)
    train={k:float((v[0]+abs(v[1]))/volume) for k,v in pool.items()}
    hold=folds[str(base.HOLDOUT_ORIGIN)]
    winner=min(POLICIES,key=train.__getitem__)
    accepted=winner!="incumbent" and train[winner]<=train["incumbent"]-.001 and hold[winner]<=hold["incumbent"]-.001 and wins[winner]>=2
    return dict(series=len(y),horizon=HORIZON,training_scores=train,holdout_scores=hold,
                fold_scores=folds,diagnostics=details,train_fold_wins=wins,training_winner=winner,
                accepted=bool(accepted),selected=winner if accepted else "incumbent",
                runtime_seconds=time.monotonic()-start,champion_forecast_calls=champion_calls,
                cached_feature_blocks=len(feature_cache),public_phases_used=False,
                reused_phase0_holdout_exploratory=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--data-dir",type=Path,default=Path("."))
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    data=read_sales(args.data_dir/"Phase 0 - Sales.csv")
    if len(data)!=15053: raise ValueError("Full catalogue required")
    receipt=benchmark(data)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt),flush=True)
