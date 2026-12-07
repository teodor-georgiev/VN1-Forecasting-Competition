"""Time-ordered categorical encodings for 13-week VN1 forecasting."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import hashlib,json,time,runpy
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb
ROOT=Path(os.environ.get("VN1_RESEARCH_ROOT","."))
PREV=ROOT/"vn1-category-screen-v1"
OUT=ROOT/"vn1-ordered-encoding-v1"
SRC=Path(os.environ.get("VN1_PREPARED_PARQUET","prepared.parquet"))
old=runpy.run_path(str(Path(__file__).with_name("vn1_category_screen.py")))
H=13;FOLDS=(118,144);GROUPS=old["GROUPS"];ALPHA=20.
CANDIDATES=("numeric","ordered_te","woe","ordered_both","ordered_native")
score=old["score"];save=old["save"];digest=old["digest"];fit=old["fit"]
class OrderedStats:
    def __init__(self,y,ids,ix):
        self.ix=ix;self.origins=np.arange(31,y.shape[1]-H+1,3)
        self.n=len(y);self.groups=[]
        # Window-level targets: mean volume and activity in each horizon block.
        ys=[];ev=[]
        for t in self.origins:
            ys.append(np.column_stack((y[:,t:t+7].mean(1),y[:,t+7:t+H].mean(1))))
            ev.append(np.column_stack(((y[:,t:t+7]>0).any(1),(y[:,t+7:t+H]>0).any(1))))
        ys=np.asarray(ys);ev=np.asarray(ev,dtype=float)
        self.global_y=np.cumsum(ys.sum(1),axis=0)
        self.global_ev=np.cumsum(ev.sum(1),axis=0)
        for cols in GROUPS:
            _,g=np.unique(ids[:,cols],axis=0,return_inverse=True)
            n=int(g.max())+1
            count=np.bincount(g,minlength=n)
            sums=np.empty((len(self.origins),n,2));active=np.empty_like(sums)
            for i in range(len(self.origins)):
                for j in range(2):
                    sums[i,:,j]=np.bincount(g,weights=ys[i,:,j],minlength=n)
                    active[i,:,j]=np.bincount(g,weights=ev[i,:,j],minlength=n)
            self.groups.append((g[ix],count,np.cumsum(sums,axis=0),np.cumsum(active,axis=0)))
    def feature(self,e):
        k=np.searchsorted(self.origins+H,e,side="right")
        if k==0:
            z=np.zeros((len(self.ix),len(GROUPS)*2),np.float32)
            return z,z.copy()
        prior_y=self.global_y[k-1]/(self.n*k)
        prior_p=np.clip((self.global_ev[k-1]+.5)/(self.n*k+1.),1e-6,1-1e-6)
        mean=[];woe=[]
        for g,count,sums,events in self.groups:
            n=count[g,None]*k
            mu=(sums[k-1,g]+ALPHA*prior_y)/(n+ALPHA)
            p=np.clip((events[k-1,g]+ALPHA*prior_p)/(n+ALPHA),1e-6,1-1e-6)
            mean.append(np.log1p(mu))
            woe.append(np.log(p/(1-p))-np.log(prior_p/(1-prior_p)))
        return np.column_stack(mean).astype(np.float32),np.column_stack(woe).astype(np.float32)
def project(block,variant):
    base,codes,te,woe=block
    if variant=="numeric":return base,[]
    if variant=="ordered_te":return np.column_stack((base,te)),[]
    if variant=="woe":return np.column_stack((base,woe)),[]
    if variant=="ordered_both":return np.column_stack((base,te,woe)),[]
    if variant=="ordered_native":
        b=base.copy();b[:,:3]=codes[:,:3]
        return np.column_stack((b,te,woe)),[0,1,2]
    raise ValueError(variant)
def data_for(bank,y,o,v):
    es=list(range(31,o-H+1,3));assert max(es)+H<=o
    A=np.vstack([project(bank[e],v)[0] for e in es]);Y=np.vstack([y[:,e:e+H] for e in es]);B,cats=project(bank[o],v)
    assert np.isfinite(A).all() and np.isfinite(B).all()
    return A,Y,B,cats
def selftest():
    rng=np.random.default_rng(42)
    y=rng.integers(0,8,(5,60)).astype(float);ids=np.array([[0,0,0],[0,0,1],[0,1,0],[1,1,0],[1,1,2]])
    ix=np.arange(5);e=50;stats=OrderedStats(y,ids,ix)
    a,b=stats.feature(e);ts=[t for t in stats.origins if t+H<=e]
    block=np.stack([y[:,t:t+7].mean(1) for t in ts]);ev=np.stack([(y[:,t:t+7]>0).any(1) for t in ts])
    g=ids[:,0]==0;mu=(block[:,g].sum()+ALPHA*block.mean())/(block[:,g].size+ALPHA)
    prior=(ev.sum()+.5)/(ev.size+1)
    p=(ev[:,g].sum()+ALPHA*prior)/(ev[:,g].size+ALPHA)
    np.testing.assert_allclose(a[0,0],np.log1p(mu),rtol=1e-6)
    np.testing.assert_allclose(b[0,0],np.log(p/(1-p))-np.log(prior/(1-prior)),rtol=1e-5,atol=1e-7)
    changed=y.copy();changed[:,e:]+=100
    c,d=OrderedStats(changed,ids,ix).feature(e)
    np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
    assert not stats.feature(31)[0].any()
def main():
    OUT.mkdir(exist_ok=False);design=json.loads((ROOT/"vn1-ordered-encoding-v1-design.json").read_text())
    save(OUT/"design.json",design)
    (OUT/"registry.jsonl").write_text(json.dumps(dict(design,status="running"))+"\n")
    start=time.perf_counter();selftest()
    prior=json.loads((PREV/"result.json").read_text());assert prior["status"]=="completed"
    dates=pd.read_parquet(SRC,columns=["ds"]).ds.drop_duplicates().sort_values().tolist()
    end=max(FOLDS)+H;cutoff=pd.Timestamp(dates[end-1])
    raw=pd.read_parquet(SRC,columns=["Client","Warehouse","Product","ds","y"],filters=[("ds","<=",cutoff)])
    wide=raw.pivot(index=["Client","Warehouse","Product"],columns="ds",values="y").sort_index(axis=1)
    assert wide.shape==(15053,end) and wide.notna().all().all()
    ids=np.asarray(wide.index.tolist());y=wide.to_numpy(float)
    ix=np.sort(np.random.default_rng(42).choice(len(ids),500,replace=False));sample=y[ix]
    source=hashlib.sha256(SRC.read_bytes()).hexdigest()
    assert source==prior["meta"]["source_sha256"] and digest(ids[ix])==prior["meta"]["keys_sha256"] and digest(y,ids)==prior["meta"]["data_sha256"]
    ctx=old["Context"](y,ids,ix);enc=OrderedStats(y,ids,ix)
    orig=set()
    for o in FOLDS:
        for e in (o-H,o):orig.update(range(31,e-H+1,3));orig.add(e)
    bank={}
    for e in sorted(orig):
        b,c,_=ctx.feature(e);te,w=enc.feature(e);bank[e]=(b,c,te,w)
    # Full-catalogue causal perturbation (all targets at/after inner origin).
    changed=y.copy();changed[:,105:]+=100
    a,b=enc.feature(105);c,d=OrderedStats(changed,ids,ix).feature(105)
    np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
    meta=dict(source_sha256=source,keys_sha256=digest(ids[ix]),data_sha256=digest(y,ids),
        series=len(ix),context_series=len(y),folds=FOLDS,alpha=ALPHA,
        encoder_features_each=12,bank_seconds=time.perf_counter()-start,lightgbm=lgb.__version__,
        source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),prior_sha256=hashlib.sha256((PREV/"result.json").read_bytes()).hexdigest())
    result=dict(status="running",design=design,meta=meta,folds=[])
    save(OUT/"result.json",result)
    for o in FOLDS:
        prev=next(r for r in prior["folds"] if r["origin"]==o)
        row=dict(origin=o,inner=o-H,inner_scores={},outer={})
        for v in CANDIDATES[1:]:
            A,Y,B,cats=data_for(bank,sample,o-H,v);truth=sample[:,o-H:o]
            for k in ("direct","vector"):
                tick=time.perf_counter();p,_=fit(k,A,Y,B,cats)
                row["inner_scores"][k+"_"+v]=dict(score=score(truth,p),seconds=time.perf_counter()-tick,features=A.shape[1],cats=cats)
            save(OUT/f"progress-{o}.json",row)
            print("INNER",o,v,{k:row["inner_scores"][k+"_"+v]["score"]["primary"] for k in ("direct","vector")},flush=True)
        oldpack=PREV/f"{o}-predictions.npz"
        assert hashlib.sha256(oldpack.read_bytes()).hexdigest()==prev["prediction_sha256"]
        oldp=np.load(oldpack,allow_pickle=False)
        truth=sample[:,o:o+H];np.testing.assert_array_equal(oldp["keys"],ids[ix]);np.testing.assert_array_equal(oldp["actual"],truth)
        pred={}
        for k in ("direct","vector"):
            # Numeric baseline from exact existing bank and identical model recipe.
            A,Y,B,cats=data_for(bank,sample,o,"numeric")
            assert digest(A,Y,B)==prev["outer"][k]["numeric"]["bank_sha256"]
            base=prev["inner_scores"][k+"_numeric"];row["inner_scores"][k+"_numeric"]=dict(base,reused=True)
            chosen=min(CANDIDATES,key=lambda v:row["inner_scores"][k+"_"+v]["score"]["primary"])
            if row["inner_scores"][k+"_"+chosen]["score"]["primary"]>base["score"]["primary"]*(1-.001):chosen="numeric"
            pred[k+"_numeric"]=oldp[k+"_numeric"];pred[k+"_prior_categories"]=oldp[k+"_selected"]
            row["outer"][k]=dict(selected=chosen,numeric=score(truth,pred[k+"_numeric"]),prior_categories=score(truth,pred[k+"_prior_categories"]))
            if chosen=="numeric":p=pred[k+"_numeric"]
            else:
                A,Y,B,cats=data_for(bank,sample,o,chosen);tick=time.perf_counter()
                p,models=fit(k,A,Y,B,cats)
                mod=OUT/f"{o}-{k}-{chosen}.json";save(mod,models)
                row["outer"][k]["receipt"]=dict(seconds=time.perf_counter()-tick,bank_sha256=digest(A,Y,B),model_sha256=hashlib.sha256(mod.read_bytes()).hexdigest())
            pred[k+"_selected"]=p
            sc=score(truth,p);e=pd.Series((p-truth).ravel());den=truth.sum()
            assert abs(float(e.abs().sum()/den+abs(e.sum()/den))-sc["primary"])<1e-12
            row["outer"][k]["selected_score"]=sc
        f=OUT/f"{o}-predictions.npz";np.savez_compressed(f,keys=ids[ix],actual=truth,**pred)
        row["prediction_sha256"]=hashlib.sha256(f.read_bytes()).hexdigest()
        result["folds"].append(row);save(OUT/"result.json",result)
        print("OUTER",o,json.dumps(row["outer"]),flush=True)
    packs=[np.load(OUT/f"{o}-predictions.npz") for o in FOLDS]
    a=np.concatenate([q["actual"] for q in packs])
    agg={k:score(a,np.concatenate([q[k] for q in packs])) for k in pred}
    result.update(status="completed",aggregate=agg,wall_seconds=time.perf_counter()-start)
    save(OUT/"result.json",result)
    with (OUT/"registry.jsonl").open("a") as f:f.write(json.dumps(dict(status="completed",aggregate=agg,result_sha256=hashlib.sha256((OUT/"result.json").read_bytes()).hexdigest()))+"\n")
    print("RESULT",json.dumps(agg),flush=True)
if __name__=="__main__":main()
