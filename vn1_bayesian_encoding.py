"""Regularized maturity-aware encoders; bounded retrospective VN1 feature ablation."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd,lightgbm as lgb,hashlib,json,time,runpy
from pathlib import Path
ROOT=Path(os.environ.get("VN1_RESEARCH_ROOT","."))
SRC=Path(os.environ.get("VN1_PREPARED_PARQUET","prepared.parquet"))
old=runpy.run_path(str(Path(__file__).with_name("vn1_category_screen.py")))
OUT=ROOT/"vn1-bayesian-encoding-v2";PREV=ROOT/"vn1-category-screen-v1"
H=13;FOLDS=(118,144);ALPHA=100.
GROUPS=old["GROUPS"];score=old["score"];digest=old["digest"];save=old["save"]
RECIPES={"stationary":(None,False),"recent13":(13.,False),"hierarchical26":(26.,True)}
def encoded_bank(y,ids,ix,origins):
    """Streaming sufficient statistics; each completed window enters exactly once."""
    groups=[]
    for cols in GROUPS:
        _,g=np.unique(ids[:,cols],axis=0,return_inverse=True)
        groups.append((g,np.bincount(g),g[ix]))
    snapshots={}
    base=old["Context"](y,ids,ix)
    for recipe,(half,hier) in RECIPES.items():
        stats=[np.zeros((len(cnt),2,2),float) for g,cnt,sg in groups]
        glob=np.zeros((2,2));mass=0.;last=31;t=31
        for e in sorted(origins):
            # All targets in [t,t+H) mature by e; no partial-window lookahead.
            while t+H<=e:
                decay=1. if half is None else 2.**(-(t-last)/half)
                glob*=decay;mass*=decay
                for s in stats:s*=decay
                v=np.column_stack([y[:,t:t+7].mean(1),y[:,t+7:t+H].mean(1)])
                a=np.column_stack([(y[:,t:t+7]>0).any(1),(y[:,t+7:t+H]>0).any(1)]).astype(float)
                w=3./H
                glob[:,0]+=v.sum(0)*w;glob[:,1]+=a.sum(0)*w;mass+=w
                for (g,cnt,sg),s in zip(groups,stats):
                    for j in range(2):
                        s[:,j,0]+=np.bincount(g,weights=v[:,j],minlength=len(cnt))*w
                        s[:,j,1]+=np.bincount(g,weights=a[:,j],minlength=len(cnt))*w
                last=t;t+=3
            # Decay from most recent matured window to issue time; this lowers effective support.
            fac=1. if half is None else 2.**(-max(0,e-H-last)/half)
            n=mass*fac*len(y)
            prior_mu=glob[:,0]*fac/max(n,1e-12)
            prior_p=(glob[:,1]*fac+.5)/(n+1)
            mu=[];prob=[];features=[]
            for j,((g,cnt,sg),s) in enumerate(zip(groups,stats)):
                support=cnt[sg,None]*mass*fac
                if hier and j>=3:
                    p1,p2=GROUPS[j]
                    mu0=(mu[p1]+mu[p2])*.5
                    p0=(prob[p1]+prob[p2])*.5
                else:mu0=prior_mu;p0=prior_p
                m=(s[sg,:,0]*fac+ALPHA*mu0)/(support+ALPHA)
                p=(s[sg,:,1]*fac+ALPHA*p0)/(support+ALPHA)
                mu.append(m);prob.append(p)
                p=np.clip(p,1e-6,1-1e-6);q=np.clip(prior_p,1e-6,1-1e-6)
                features.extend([np.log1p(m),np.log(p/(1-p))-np.log(q/(1-q))])
            snapshots[(recipe,e)]=np.column_stack(features).astype(np.float32)
    for e in sorted(origins):
        b,_,_=base.feature(e);snapshots[("numeric",e)]=b
    return snapshots
def matrices(bank,y,o,recipe):
    es=list(range(31,o-H+1,3));assert max(es)+H<=o
    def x(e):
        b=bank["numeric",e]
        return b if recipe=="numeric" else np.column_stack((b,bank[recipe,e]))
    A=np.vstack([x(e) for e in es]);Y=np.vstack([y[:,e:e+H] for e in es]);B=x(o)
    assert np.isfinite(A).all() and np.isfinite(B).all()
    return A,Y,B
def fit(A,Y,B):
    return old["fit"]("vector",A,Y,B,[])
def selftest():
    rng=np.random.default_rng(42);y=rng.integers(0,8,(5,60)).astype(float)
    ids=np.array([[0,0,0],[0,0,1],[0,1,0],[1,1,0],[1,1,2]])
    ix=np.arange(5);e=50;f=encoded_bank(y,ids,ix,[44,e])
    ts=[t for t in range(31,e-H+1,3)]
    v=np.stack([y[:,t:t+7].mean(1) for t in ts]);g=ids[:,0]==0;w=3./H
    manual=(v[:,g].sum()*w+ALPHA*v.mean())/(v[:,g].size*w+ALPHA)
    np.testing.assert_allclose(f["stationary",e][0,0],np.log1p(manual),rtol=1e-6)
    altered=y.copy();altered[:,e:]+=100
    z=encoded_bank(altered,ids,ix,[44,e])
    for key in f:np.testing.assert_array_equal(f[key],z[key])
def main():
    OUT.mkdir(exist_ok=False);design=json.loads((ROOT/"vn1-bayesian-encoding-v2-design.json").read_text())
    save(OUT/"design.json",design);(OUT/"registry.jsonl").write_text(json.dumps(dict(design,status="running"))+"\n")
    start=time.perf_counter();selftest()
    prev=json.loads((PREV/"result.json").read_text());assert prev["status"]=="completed"
    dates=pd.read_parquet(SRC,columns=["ds"]).ds.drop_duplicates().sort_values().tolist()
    end=max(FOLDS)+H;cutoff=pd.Timestamp(dates[end-1])
    raw=pd.read_parquet(SRC,columns=["Client","Warehouse","Product","ds","y"],filters=[("ds","<=",cutoff)])
    wide=raw.pivot(index=["Client","Warehouse","Product"],columns="ds",values="y").sort_index(axis=1)
    assert wide.shape==(15053,end) and wide.notna().all().all()
    ids=np.asarray(wide.index.tolist());y=wide.to_numpy(float)
    ix=np.sort(np.random.default_rng(42).choice(len(ids),500,replace=False));sample=y[ix]
    source=hashlib.sha256(SRC.read_bytes()).hexdigest()
    assert source==prev["meta"]["source_sha256"] and digest(ids[ix])==prev["meta"]["keys_sha256"] and digest(y,ids)==prev["meta"]["data_sha256"]
    origins=set()
    for o in FOLDS:
        for e in (o-26,o-13,o):origins.update(range(31,e-H+1,3));origins.add(e)
    bank=encoded_bank(y,ids,ix,origins)
    # Full-catalogue future-label perturbation on all three schemes.
    z=y.copy();z[:,105:]+=100;test=encoded_bank(z,ids,ix,[105])
    for k in ("numeric",*RECIPES):np.testing.assert_array_equal(test[k,105],bank[k,105])
    meta=dict(source_sha256=source,keys_sha256=digest(ids[ix]),data_sha256=digest(y,ids),series=500,context_series=len(y),alpha=ALPHA,recipes=RECIPES,bank_seconds=time.perf_counter()-start,lightgbm=lgb.__version__,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    result=dict(status="running",design=design,meta=meta,folds=[])
    save(OUT/"result.json",result)
    for o in FOLDS:
        row=dict(origin=o,inner_origins=[o-26,o-13],inner={},outer={})
        pr=next(f for f in prev["folds"] if f["origin"]==o)
        innerpred={};truth=np.concatenate([sample[:,e:e+H] for e in row["inner_origins"]])
        for recipe in ("numeric",*RECIPES):
            preds=[];times=[]
            for e in row["inner_origins"]:
                A,Y,B=matrices(bank,sample,e,recipe);tick=time.perf_counter()
                p,_=fit(A,Y,B);preds.append(p);times.append(time.perf_counter()-tick)
            sc=[score(sample[:,e:e+H],p) for e,p in zip(row["inner_origins"],preds)]
            row["inner"][recipe]=dict(pooled=score(truth,np.concatenate(preds)),folds=sc,seconds=sum(times),features=A.shape[1])
            save(OUT/f"progress-{o}.json",row)
            print("INNER",o,recipe,row["inner"][recipe]["pooled"]["primary"],flush=True)
        baseline=row["inner"]["numeric"]
        eligible=[k for k in RECIPES if row["inner"][k]["pooled"]["primary"]<=baseline["pooled"]["primary"]*.999 and all(a["primary"]<b["primary"] for a,b in zip(row["inner"][k]["folds"],baseline["folds"]))]
        chosen=min(eligible,key=lambda k:row["inner"][k]["pooled"]["primary"]) if eligible else "numeric"
        f=PREV/f"{o}-predictions.npz"
        assert hashlib.sha256(f.read_bytes()).hexdigest()==pr["prediction_sha256"]
        pack=np.load(f,allow_pickle=False);actual=sample[:,o:o+H]
        np.testing.assert_array_equal(pack["keys"],ids[ix]);np.testing.assert_array_equal(pack["actual"],actual)
        A,Y,B=matrices(bank,sample,o,"numeric")
        assert digest(A,Y,B)==pr["outer"]["vector"]["numeric"]["bank_sha256"]
        base=pack["vector_numeric"];p=base
        if chosen!="numeric":
            A,Y,B=matrices(bank,sample,o,chosen);tick=time.perf_counter();p,model=fit(A,Y,B)
            path=OUT/f"{o}-{chosen}-model.json";save(path,model)
            row["outer"]["receipt"]=dict(seconds=time.perf_counter()-tick,bank_sha256=digest(A,Y,B),model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        sc=score(actual,p);err=pd.Series((p-actual).ravel())
        assert abs(float((err.abs().sum()+abs(err.sum()))/actual.sum())-sc["primary"])<1e-12
        row["outer"].update(selected=chosen,numeric=score(actual,base),candidate=sc)
        path=OUT/f"{o}-predictions.npz";np.savez_compressed(path,keys=ids[ix],actual=actual,numeric=base,candidate=p)
        row["pred_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest();result["folds"].append(row);save(OUT/"result.json",result)
        print("OUTER",o,json.dumps(row["outer"]),flush=True)
    packs=[np.load(OUT/f"{o}-predictions.npz") for o in FOLDS];a=np.concatenate([p["actual"] for p in packs])
    aggregate={k:score(a,np.concatenate([p[k] for p in packs])) for k in ("numeric","candidate")}
    result.update(status="completed",aggregate=aggregate,wall_seconds=time.perf_counter()-start);save(OUT/"result.json",result)
    with (OUT/"registry.jsonl").open("a") as f:f.write(json.dumps(dict(status="completed",aggregate=aggregate,result_sha256=hashlib.sha256((OUT/"result.json").read_bytes()).hexdigest()))+"\n")
    print("RESULT",json.dumps(aggregate),flush=True)
if __name__=="__main__":main()
