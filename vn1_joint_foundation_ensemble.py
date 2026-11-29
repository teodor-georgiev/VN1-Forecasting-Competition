"""Joint zero-shot and ML specialist routing on completed chronological windows."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from vn1_from_scratch import KEYS,HORIZON,read_sales
import vn1_adaptive_specialist_ensemble as adaptive
import vn1_high_volume_specialist as high
import vn1_weekly_intermittent as intermittent
from vn1_foundation_model_pilot import MODEL_IDS,build_predictor,predict_in_batches

WEEKLY=tuple((j,j+1) for j in range(HORIZON))
BLOCKS=adaptive.BLOCKS
REVISIONS={"chronos2-small":"ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a",
           "timesfm2.5":"1d952420fba87f3c6dee4f240de0f1a0fbc790e3"}
LIMIT=128
CONTROLS=("incumbent","high_lgb25","fixed25","old_adaptive","ml_block","ml_weekly")
POLICIES=CONTROLS+("joint_fixed25","joint_block","joint_weekly")
MIN_GAIN=.001

def selected(y,limit=LIMIT):
    r=adaptive.matrix._regimes(y)
    vol=y[:,-13:].sum(axis=1)
    groups=[]
    for g in range(4):
        ix=np.flatnonzero(r==g)
        groups.append(ix[np.argsort(-vol[ix],kind="stable")[:limit]])
    return np.sort(np.concatenate(groups))

def metadata(ids,y,origin,model):
    if model not in REVISIONS or y.shape[1]<origin or len(ids)!=len(y):
        raise ValueError("Invalid cache provenance")
    digest=hashlib.sha256(np.ascontiguousarray(y[:,:origin],dtype="<f8").tobytes()).hexdigest()
    keys=hashlib.sha256(ids[KEYS].to_csv(index=False).encode()).hexdigest()
    return dict(model=model,checkpoint=MODEL_IDS[model],revision=REVISIONS[model],
                origin=int(origin),horizon=HORIZON,series=len(ids),keys_sha256=keys,history_sha256=digest)

def validate_prediction(ix,p,n):
    if ix.ndim!=1 or ix.dtype.kind not in "iu" or len(ix)!=len(np.unique(ix)) or (len(ix) and (ix.min()<0 or ix.max()>=n)):
        raise ValueError("Invalid cache selection")
    if p.shape!=(len(ix),HORIZON) or not np.isfinite(p).all() or (p<0).any():
        raise ValueError("Invalid cache predictions")

def write_cache(path,ids,y,origin,ix,p,model):
    path=Path(path)
    if path.exists(): raise FileExistsError(path)
    validate_prediction(ix,p,len(y))
    meta=metadata(ids,y,origin,model)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,indices=ix,prediction=p,metadata=np.array(json.dumps(meta,sort_keys=True)))

def read_cache(path,ids,y,origin,ix,model):
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f["metadata"]))
        old=f["indices"];p=f["prediction"]
    if meta!=metadata(ids,y,origin,model) or not np.array_equal(old,ix):
        raise ValueError("Cache identity mismatch")
    validate_prediction(old,p,len(y))
    return p

def cache_predictions(data,model,root):
    import torch
    from huggingface_hub import snapshot_download
    torch.set_num_threads(2)
    checkpoint=snapshot_download(MODEL_IDS[model],revision=REVISIONS[model],
        allow_patterns=["*.json","*.safetensors","*.bin","*.model"])
    infer=build_predictor(model,device="cpu",batch_size=16,checkpoint=checkpoint)
    y=adaptive.base._history_matrix(data);ids=data[KEYS].reset_index(drop=True)
    for o in (*adaptive.base.TRAIN_EVAL_ORIGINS,adaptive.base.HOLDOUT_ORIGIN):
        past=y[:,:o];ix=selected(past)
        tick=time.monotonic()
        p=predict_in_batches(past[ix],infer,batch_size=16) if len(ix) else np.empty((0,HORIZON))
        write_cache(root/model/f"{o}.npz",ids,past,o,ix,p,model)
        print("VN1_FOUNDATION_CACHE",model,o,len(ix),time.monotonic()-tick,flush=True)

def foundation_experts(regime,control,ix,chronos,timesfm):
    validate_prediction(ix,chronos,len(control))
    validate_prediction(ix,timesfm,len(control))
    if (regime[ix]==4).any(): raise ValueError("Dormant selection")
    out={}
    for name,p in (("chronos",chronos),("timesfm",timesfm),
                    ("joint50",.5*chronos+.5*timesfm),
                    ("joint75c",.75*chronos+.25*timesfm),
                    ("joint75t",.25*chronos+.75*timesfm)):
        raw=control.copy();raw[ix]=.75*control[ix]+.25*p
        out[name+"_raw25"]=raw
        for pct in (25,50):
            w=pct/100
            proposed=control.copy();proposed[ix]=(1-w)*control[ix]+w*p
            anchored=control.copy()
            for g in range(4):
                m=np.zeros(len(control),dtype=bool)
                m[ix[regime[ix]==g]]=True
                if m.any():
                    anchored[m]=adaptive.matrix._conserve(proposed,control,m)[m]
            out[f"{name}_anchored{pct}"]=anchored
    return out

def apply(regime,pred,weights,blocks):
    c=pred["incumbent"]
    out=c.copy()
    for g in range(4):
        m=regime==g
        for b,(lo,hi) in enumerate(blocks):
            name,w=weights.get(f"{g}:{b}",("incumbent",0.))
            if w:
                if not 0<=w<=1 or name not in pred: raise ValueError("Invalid route")
                out[m,lo:hi]=(1-w)*c[m,lo:hi]+w*pred[name][m,lo:hi]
    if not np.isfinite(out).all() or (out<0).any(): raise ValueError("Invalid output")
    return out

def fit(records,cutoff,blocks):
    """Fit on completed OOF expert forecasts only, with global signed-bias penalty."""
    default=("incumbent",0.)
    weights={f"{g}:{b}":default for g in range(4) for b in range(len(blocks))}
    origins=[int(r["origin"]) for r in records]
    if origins!=sorted(set(origins)) or any(o+HORIZON>cutoff for o in origins):
        raise ValueError("Router requires completed unique historical windows")
    if not records or (blocks==WEEKLY and len(records)<2): return weights
    names=set(records[0]["pred"])
    for r in records:
        shape=(len(r["regime"]),HORIZON)
        if set(r["pred"])!=names or r["truth"].shape!=shape or not np.isfinite(r["truth"]).all() or (r["truth"]<0).any():
            raise ValueError("Invalid OOF data")
        if any(p.shape!=shape or not np.isfinite(p).all() or (p<0).any() for p in r["pred"].values()):
            raise ValueError("Invalid OOF expert forecast")
    a=sum(float(np.abs(r["pred"]["incumbent"]-r["truth"]).sum()) for r in records)
    s=sum(float((r["pred"]["incumbent"]-r["truth"]).sum()) for r in records)
    penalty=0.
    options={}
    strength=(.5,1.) if len(records)>=2 else (.5,)
    shrink=.005 if blocks==WEEKLY else .002
    minimum=200 if blocks==WEEKLY else 100
    for g in range(4):
        prefix="high_" if g<3 else "int_"
        candidates=sorted(n for n in names if n.startswith(prefix))
        masks=[r["regime"]==g for r in records]
        for b,(lo,hi) in enumerate(blocks):
            key=f"{g}:{b}"
            pairs=[(r["pred"]["incumbent"][m,lo:hi],r["truth"][m,lo:hi]) for r,m in zip(records,masks)]
            ae0=sum(float(np.abs(c-y).sum()) for c,y in pairs)
            se0=sum(float((c-y).sum()) for c,y in pairs)
            opts={default:(0.,0.,0.)}
            if sum(len(c) for c,y in pairs)>=minimum and ae0>0:
                for n in candidates:
                    for w in strength:
                        ae=se=0.
                        for r,m,(c,y) in zip(records,masks,pairs):
                            d=(1-w)*c+w*r["pred"][n][m,lo:hi]-y
                            ae+=float(np.abs(d).sum());se+=float(d.sum())
                        opts[(n,w)]=(ae-ae0,se-se0,shrink*w*ae0)
            options[key]=opts
    for _ in range(3):
        changed=False
        for key,opts in options.items():
            previous=weights[key]
            da,ds,dp=opts[previous]
            a-=da;s-=ds;penalty-=dp
            chosen=min(opts,key=lambda k:a+opts[k][0]+abs(s+opts[k][1])+penalty+opts[k][2])
            weights[key]=chosen;changed|=chosen!=previous
            da,ds,dp=opts[chosen]
            a+=da;s+=ds;penalty+=dp
        if not changed: break
    return weights

def benchmark(data,root,*,cluster=None):
    controls=POLICIES if cluster is not None else CONTROLS
    policies=POLICIES+tuple(cluster.candidates) if cluster is not None else POLICIES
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

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=tuple(REVISIONS))
    p.add_argument("--cache-dir",type=Path,required=True)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    data=read_sales(Path("Phase 0 - Sales.csv"))
    if len(data)!=15053: raise ValueError("Full catalogue required")
    if args.model: cache_predictions(data,args.model,args.cache_dir);return
    if args.output is None: raise ValueError("Output required for combined benchmark")
    if args.output.exists(): raise FileExistsError(args.output)
    result=benchmark(data,args.cache_dir)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print("VN1_JOINT_RESULT="+json.dumps(result),flush=True)

if __name__=="__main__": main()
