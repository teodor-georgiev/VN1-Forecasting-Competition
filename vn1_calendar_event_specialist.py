"""VN1 calendar-event ablation, using only historical sales and known future dates."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from dateutil.easter import easter
import vn1_high_volume_specialist as high
import vn1_weekly_intermittent as intermittent
import vn1_adaptive_specialist_ensemble as adaptive
from vn1_from_scratch import KEYS,HORIZON,read_sales

EVENTS=("new_year","valentine","easter","us_memorial","us_july4","us_labor",
        "halloween","thanksgiving","black_friday","cyber_monday","christmas")
POLICIES=("incumbent","accepted_fixed25","matched_lgb25","matched_lgb50",
          "calendar25","calendar50","calendar_ensemble25")
def nth_weekday(year,month,weekday,n):
    d=pd.Timestamp(year,month,1)
    return d+pd.Timedelta(days=(weekday-d.weekday())%7+7*(n-1))
def event_dates(year):
    thanks=nth_weekday(year,11,3,4)
    memorial=pd.Timestamp(year,5,31)
    memorial-=pd.Timedelta(days=memorial.weekday())
    return dict(new_year=pd.Timestamp(year,1,1),valentine=pd.Timestamp(year,2,14),
        easter=pd.Timestamp(easter(year)),us_memorial=memorial,us_july4=pd.Timestamp(year,7,4),
        us_labor=nth_weekday(year,9,0,1),halloween=pd.Timestamp(year,10,31),
        thanksgiving=thanks,black_friday=thanks+pd.Timedelta(days=1),
        cyber_monday=thanks+pd.Timedelta(days=4),christmas=pd.Timestamp(year,12,25))
def calendar(dates):
    dates=pd.DatetimeIndex(dates)
    if not len(dates) or np.any(dates.weekday!=0):
        raise ValueError("Expected Monday week-start labels")
    cols={}
    for name in EVENTS:
        week=np.zeros(len(dates),dtype=np.int8)
        before=week.copy(); after=week.copy()
        for year in range(dates.min().year-1,dates.max().year+2):
            day=event_dates(year)[name]
            monday=day-pd.Timedelta(days=day.weekday())
            week|=(dates==monday)
            before|=(dates==monday-pd.Timedelta(weeks=1))
            after|=(dates==monday+pd.Timedelta(weeks=1))
        cols[name+"_week"]=week
        cols[name+"_before"]=before
        cols[name+"_after"]=after
    w=dates.isocalendar().week.to_numpy(dtype=float)
    cols["week_sin"]=np.sin(2*np.pi*w/52.1775)
    cols["week_cos"]=np.cos(2*np.pi*w/52.1775)
    cols["month"]=dates.month.to_numpy()
    return pd.DataFrame(cols)

def design(y,ids,control,dates):
    dates=pd.DatetimeIndex(dates)
    if len(dates)!=y.shape[1] or not np.all(np.diff(dates.asi8)==pd.Timedelta(weeks=1).value):
        raise ValueError("Date/history misalignment")
    m=high.eligible(y)
    x=high.design(y,ids,control,m)
    hist=calendar(dates)
    future=calendar(pd.date_range(dates[-1]+pd.Timedelta(weeks=1),periods=HORIZON,freq="7D"))
    for name in future:
        x[name]=np.tile(future[name].to_numpy(),int(m.sum()))
    # Historical group-specific event lift vs preceding non-event local baseline.
    # All occurrences and reference windows must have ended before this cutoff.
    for key in ("Client","Warehouse"):
        codes,_=pd.factorize(ids[key],sort=True)
        agg=np.zeros((codes.max()+1,y.shape[1]))
        np.add.at(agg,codes,y)
        for event in EVENTS:
            weeks=np.flatnonzero(hist[event+"_week"].to_numpy())
            weeks=weeks[weeks>=5]
            if len(weeks):
                a=agg[:,weeks].sum(axis=1)
                ref=sum(agg[:,t-5:t-1].mean(axis=1) for t in weeks)
                lift=np.clip((a+100)/(ref+100),.25,4.)
            else: lift=np.ones(len(agg))
            x[key.lower()+"_"+event+"_lift"]=np.repeat(lift[codes[m]],HORIZON)
    if not np.isfinite(x.to_numpy()).all(): raise ValueError("Nonfinite calendar design")
    return x

def benchmark(data):
    start=time.monotonic()
    base=high.base;matrix=high.matrix
    y=base._history_matrix(data);ids=data[KEYS].reset_index(drop=True)
    dates=pd.to_datetime(data.columns[len(KEYS):])
    opts=dict(trees=160,activity_trees=100,client_cap=16)
    cc={};hc={};ec={};ic={};folds={};details={}
    total={k:np.zeros(2) for k in POLICIES};wins=dict.fromkeys(POLICIES,0);demand=0.
    for o in (*base.TRAIN_EVAL_ORIGINS,base.HOLDOUT_ORIGIN):
        prior=base.completed_oof_origins(o)
        for t in (*prior,o):
            if t not in cc:
                cc[t],_=base.champion_forecast(data.iloc[:,:len(KEYS)+t],**opts)
        def control_at(t):
            c=cc[t]
            r=intermittent.completed_bias_records(y,t,cc)
            return matrix.persistent.candidate_forecasts(data.iloc[:,:len(KEYS)+t],c,r)[0]["group_unscaled25"] if r else c
        for t in prior:
            if t not in hc:
                c=control_at(t)
                hc[t]=high.record(y[:,:o],ids,t,c)
                ec[t]=design(y[:,:t],ids,c,dates[:t])
        c=control_at(o);past=y[:,:o];m=high.eligible(past)
        hp,hm=high.forecasts(past,ids,c,[hc[t] for t in prior],iterations=300)
        ip,im=intermittent.forecasts(past,ids,c,feature_cache=ic)
        regime=matrix._regimes(past)
        fixed=adaptive.combine(regime,{"incumbent":c,"h":hp["ensemble25"],"i":ip["weekly_quantile25"]},"h","i")
        # Identical labels, sample weights and tree parameters as high-volume LGBM.
        X=pd.concat([ec[t] for t in prior],ignore_index=True)
        target=np.concatenate([hc[t]["target"] for t in prior])
        weight=np.concatenate([hc[t]["weight"] for t in prior])
        weight=np.minimum(weight,np.quantile(weight,.99));weight/=weight.mean()
        model=lgb.LGBMRegressor(objective="regression_l1",n_estimators=300,num_leaves=31,
            learning_rate=.05,min_child_samples=80,reg_lambda=4,max_bin=127,n_jobs=2,random_state=2026,verbosity=-1)
        tick=time.monotonic();model.fit(X,target,sample_weight=weight)
        test=design(past,ids,c,dates[:o])
        q=c.copy();q[m]=np.maximum(0,c[m]+(np.clip(model.predict(test),-2,2)*test["scale"].to_numpy()).reshape(-1,HORIZON))
        def blend(pct):
            w=pct/100
            return matrix._conserve((1-w)*c+w*q,c,m)
        cal25,cal50=blend(25),blend(50)
        # Match the accepted fixed25 high-volume mixture: replace its LGBM
        # component, retaining half CatBoost contribution and intermittent25.
        # This is a blend of already-conserved policies, not a refit on holdout.
        e25=c.copy();e25[m]=.5*cal25[m]+.5*hp["cat25"][m]
        joint=adaptive.combine(regime,{"incumbent":c,"h":e25,"i":ip["weekly_quantile25"]},"h","i")
        pred={"incumbent":c,"accepted_fixed25":fixed,"matched_lgb25":hp["lgb25"],
              "matched_lgb50":hp["lgb50"],"calendar25":cal25,"calendar50":cal50,"calendar_ensemble25":joint}
        truth=y[:,o:o+HORIZON];vol=float(truth.sum())
        errors={k:np.array([np.abs(p-truth).sum(),(p-truth).sum()]) for k,p in pred.items()}
        s={k:float((e[0]+abs(e[1]))/vol) for k,e in errors.items()}
        folds[str(o)]=s
        details[str(o)]={"features":len(X.columns),"rows":len(X),"calendar_fit_predict_seconds":time.monotonic()-tick,
            "components":{k:{"wape":float(e[0]/vol),"pbias":float(e[1]/vol)} for k,e in errors.items()}}
        if o!=base.HOLDOUT_ORIGIN:
            demand+=vol
            for k,e in errors.items():
                total[k]+=e;wins[k]+=int(s[k]<min(s[x] for x in POLICIES[:4]))
        print("VN1_CALENDAR_FOLD",o,s,flush=True)
    train={k:float((e[0]+abs(e[1]))/demand) for k,e in total.items()}
    hold=folds[str(base.HOLDOUT_ORIGIN)]
    winner=min(POLICIES,key=train.__getitem__)
    accepted=winner not in POLICIES[:4] and train[winner]<=min(train[k] for k in POLICIES[:4])-.001 and hold[winner]<=min(hold[k] for k in POLICIES[:4])-.001 and wins[winner]>=2
    return dict(series=len(y),training_scores=train,holdout_scores=hold,fold_scores=folds,diagnostics=details,
        training_winner=winner,accepted=bool(accepted),selected=winner if accepted else "retain_control",
        train_fold_wins=wins,runtime_seconds=time.monotonic()-start,public_phases_used=False,
        country_mapping_verified=False,reused_phase0_holdout_exploratory=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    data=read_sales(Path("Phase 0 - Sales.csv"))
    if len(data)!=15053: raise ValueError("Full catalogue required")
    result=benchmark(data)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print("VN1_CALENDAR_RESULT="+json.dumps(result),flush=True)
