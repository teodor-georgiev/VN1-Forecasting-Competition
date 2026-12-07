"""VN1 category/hierarchy ablation, using full-catalogue historical peer context."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb
import vn1_lightgbm_ts as m
ROOT=Path(os.environ.get("VN1_RESEARCH_ROOT","."))
SRC=Path(os.environ.get("VN1_PREPARED_PARQUET","prepared.parquet"))
OUT=ROOT/"vn1-category-screen-v1"
H=13;R=40;FOLDS=(118,144)
GROUPS=((0,),(1,),(2,),(0,1),(0,2),(1,2))
CANDIDATES=("numeric","native","hierarchy","both","pair_categories")
def save(p,v):
    tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(v,indent=2));tmp.replace(p)
def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.hexdigest()
def score(y,p):
    d=np.maximum(p,0)-y;den=y.sum()
    if not den>0:raise ValueError("Empty denominator")
    w=float(np.abs(d).sum()/den);b=float(d.sum()/den)
    return dict(wape=w,bias=b,primary=w+abs(b))
class Context:
    def __init__(self,y,ids,ix):
        self.y=y;self.ids=ids;self.ix=ix;self.groups=[]
        for cols in GROUPS:
            _,g=np.unique(ids[:,cols],axis=0,return_inverse=True)
            n=int(g.max())+1
            count=np.bincount(g,minlength=n)
            sums=np.zeros((n,y.shape[1]),float);nz=np.zeros_like(sums)
            np.add.at(sums,g,y);np.add.at(nz,g,y>0)
            self.groups.append((g[ix],count,sums,nz))
    def feature(self,e):
        y=self.y[self.ix,:e];ids=self.ids[self.ix]
        base=m.features(y,ids)
        codes=np.column_stack([g for g,*_ in self.groups]).astype(np.float32)
        context=[]
        for g,count,sums,nz in self.groups:
            peers=count[g]-1
            def mean(a,b):
                a=max(0,a);width=b-a
                if width<1:raise ValueError("bad window")
                total=sums[g,a:b].sum(1)-y[:,a:b].sum(1)
                return np.maximum(total,0)/np.maximum(peers,1)/width
            v4=mean(e-4,e);v13=mean(e-13,e);v52=mean(e-52,e)
            prev=mean(e-26,e-13)
            recent_nz=(nz[g,e-13:e].sum(1)-(y[:,e-13:e]>0).sum(1))/np.maximum(peers,1)/13
            own=y[:,-13:].mean(1)
            context.extend([np.log1p(peers),np.log1p(v4),np.log1p(v13),np.log1p(v52),
                            np.log((1+v13)/(1+prev)),np.clip(recent_nz,0,1),
                            np.log((1+own)/(1+v13))])
        return base,codes,np.column_stack(context).astype(np.float32)
def project(block,variant):
    base,codes,ctx=block
    if variant=="numeric":return base,[]
    if variant=="native":
        x=base.copy();x[:,:3]=codes[:,:3];return x,[0,1,2]
    if variant=="hierarchy":return np.column_stack((base,ctx)),[]
    x=base.copy();x[:,:3]=codes[:,:3]
    if variant=="both":return np.column_stack((x,ctx)),[0,1,2]
    if variant=="pair_categories":
        return np.column_stack((x,codes[:,3:],ctx)),[0,1,2,x.shape[1],x.shape[1]+1,x.shape[1]+2]
    raise ValueError(variant)
def build_bank(ctx,origins):
    rows={}
    for e in sorted(set(origins)):
        rows[e]=ctx.feature(e)
    return rows
def data_for(bank,y,origin,variant):
    es=[e for e in range(31,origin-H+1,3)]
    assert max(es)+H<=origin
    x=[project(bank[e],variant)[0] for e in es]
    B,cats=project(bank[origin],variant)
    A=np.vstack(x);Y=np.vstack([y[:,e:e+H] for e in es])
    assert len(A)==len(Y) and np.isfinite(A).all() and np.isfinite(B).all()
    return A,Y,B,cats
def vector(A,Y,B,cats,params):
    base=Y.mean(0);F=np.broadcast_to(base,Y.shape).copy();G=np.broadcast_to(base,(len(B),Y.shape[1])).copy()
    ds=lgb.Dataset(A,label=np.zeros(len(A)),params=params,free_raw_data=False,categorical_feature=cats).construct()
    trees=[];values=[]
    for _ in range(R):
        E=Y-F;_,q=np.linalg.eigh(E.T@E);ds.set_label((E@q[:,-1]).astype("float32"))
        tree=lgb.train(dict(params,learning_rate=1.,boost_from_average=False),ds,1,keep_training_booster=True)
        s=tree.model_to_string()
        # Native categorical traversal is authoritative. Compiled numeric-only path not used here.
        a=tree.predict(A,pred_leaf=True,num_threads=1).reshape(-1).astype(int)
        b=tree.predict(B,pred_leaf=True,num_threads=1).reshape(-1).astype(int)
        n=int(a.max())+1;counts=np.bincount(a,minlength=n)
        v=np.column_stack([np.bincount(a,weights=E[:,j],minlength=n) for j in range(Y.shape[1])])
        v*=m.LR/np.maximum(counts[:,None],1)
        F+=v[a];G+=v[b];trees.append(s);values.append(v.tolist())
    model=dict(base=base.tolist(),trees=trees,values=values)
    np.testing.assert_array_equal(m.reload_vector(model,B),G)
    return G,model
def fit(kind,A,Y,B,cats):
    params=dict(m.PARAMS,cat_smooth=20.,cat_l2=10.,min_data_per_group=20,max_cat_threshold=32)
    if kind=="direct":
        pred=[];models=[]
        for j in range(H):
            ds=lgb.Dataset(A,label=Y[:,j],params=params,categorical_feature=cats)
            t=lgb.train(dict(params,learning_rate=m.LR),ds,R)
            s=t.model_to_string();p=t.predict(B,num_threads=1)
            np.testing.assert_array_equal(p,lgb.Booster(model_str=s).predict(B,num_threads=1))
            pred.append(p);models.append(s)
        return np.maximum(np.column_stack(pred),0),models
    parts=[];models=[]
    for j in (0,7):
        p,mod=vector(A,Y[:,j:j+7],B,cats,params);parts.append(p);models.append(mod)
    return np.maximum(np.column_stack(parts),0),models
def main():
    OUT.mkdir(exist_ok=False)
    design=json.loads((ROOT/"vn1-category-screen-v1-design.json").read_text())
    save(OUT/"design.json",design)
    (OUT/"registry.jsonl").write_text(json.dumps(dict(design,status="running"))+"\n")
    start=time.perf_counter()
    dates=pd.read_parquet(SRC,columns=["ds"]).ds.drop_duplicates().sort_values().tolist()
    end=max(FOLDS)+H;cutoff=pd.Timestamp(dates[end-1])
    raw=pd.read_parquet(SRC,columns=["Client","Warehouse","Product","ds","y"],filters=[("ds","<=",cutoff)])
    wide=raw.pivot(index=["Client","Warehouse","Product"],columns="ds",values="y").sort_index(axis=1)
    assert wide.shape==(15053,end) and wide.notna().all().all()
    ids=np.asarray(wide.index.tolist());y=wide.to_numpy(float)
    ix=np.sort(np.random.default_rng(42).choice(len(ids),500,replace=False))
    ctx=Context(y,ids,ix);sample=y[ix]
    # Verify future perturbations cannot alter group history features.
    changed=y.copy();changed[:,105:]+=100
    a=ctx.feature(105);b=Context(changed,ids,ix).feature(105)
    for x,z in zip(a,b):np.testing.assert_array_equal(x,z)
    # Verify exact prior base feature bank on historical origin.
    np.testing.assert_array_equal(a[0],m.features(sample[:,:105],ids[ix]))
    # Independent score fixture.
    assert abs(score(np.array([2.,3.]),np.array([1.,5.]))["primary"]-.8)<1e-12
    origins=set()
    for o in FOLDS:
        for e in (o-H,o):origins.update(range(31,e-H+1,3));origins.add(e)
    bank=build_bank(ctx,origins)
    meta=dict(series=len(ix),context_series=len(y),folds=FOLDS,source_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),
              keys_sha256=digest(ids[ix]),data_sha256=digest(y,ids),lightgbm=lgb.__version__,
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              bank_seconds=time.perf_counter()-start,category_counts=[int(c.max())+1 for _,c,*_ in []] if False else [int(count.size) for g,count,*_ in ctx.groups])
    result=dict(status="running",design=design,meta=meta,folds=[])
    save(OUT/"result.json",result)
    for o in FOLDS:
        row=dict(origin=o,inner=o-H,inner_scores={},outer={})
        for v in CANDIDATES:
            A,Y,B,cats=data_for(bank,sample,o-H,v);truth=sample[:,o-H:o]
            for kind in ("direct","vector"):
                tick=time.perf_counter();p,_=fit(kind,A,Y,B,cats);sc=score(truth,p)
                row["inner_scores"][kind+"_"+v]=dict(score=sc,seconds=time.perf_counter()-tick,features=A.shape[1],categorical=cats)
            print("INNER",o,v,{k:row["inner_scores"][k+"_"+v]["score"]["primary"] for k in ("direct","vector")},flush=True)
            save(OUT/f"progress-{o}.json",row)
        outpred={}
        for kind in ("direct","vector"):
            base=row["inner_scores"][kind+"_numeric"]["score"]["primary"]
            chosen=min(CANDIDATES,key=lambda v:row["inner_scores"][kind+"_"+v]["score"]["primary"])
            if row["inner_scores"][kind+"_"+chosen]["score"]["primary"]>base*(1-.001):chosen="numeric"
            row["outer"][kind]=dict(selected=chosen)
            for v in dict.fromkeys(("numeric",chosen)):
                A,Y,B,cats=data_for(bank,sample,o,v);tick=time.perf_counter()
                p,models=fit(kind,A,Y,B,cats);truth=sample[:,o:o+H];sc=score(truth,p)
                e=pd.Series((p-truth).ravel());den=truth.sum()
                assert abs(float(e.abs().sum()/den+abs(e.sum()/den))-sc["primary"])<1e-12
                modelpath=OUT/f"{o}-{kind}-{v}.json";save(modelpath,models)
                row["outer"][kind][v]=dict(score=sc,seconds=time.perf_counter()-tick,
                    features=A.shape[1],cats=cats,bank_sha256=digest(A,Y,B),
                    model_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest())
                outpred[kind+"_"+v]=p
            outpred[kind+"_selected"]=outpred[kind+"_"+chosen]
        f=OUT/f"{o}-predictions.npz"
        np.savez_compressed(f,keys=ids[ix],actual=sample[:,o:o+H],**outpred)
        row["prediction_sha256"]=hashlib.sha256(f.read_bytes()).hexdigest()
        result["folds"].append(row);save(OUT/"result.json",result)
        print("OUTER",o,json.dumps(row["outer"]),flush=True)
    packs=[np.load(OUT/f"{o}-predictions.npz") for o in FOLDS];actual=np.concatenate([p["actual"] for p in packs])
    aggregate={k:score(actual,np.concatenate([p[k] for p in packs])) for k in ("direct_numeric","direct_selected","vector_numeric","vector_selected")}
    result.update(status="completed",aggregate=aggregate,wall_seconds=time.perf_counter()-start)
    save(OUT/"result.json",result)
    with (OUT/"registry.jsonl").open("a") as f:f.write(json.dumps(dict(status="completed",aggregate=aggregate,result_sha256=hashlib.sha256((OUT/"result.json").read_bytes()).hexdigest()))+"\n")
    print("RESULT",json.dumps(aggregate),flush=True)
if __name__=="__main__":main()
