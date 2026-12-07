"""Causal multi-horizon LightGBM vector-leaf expert for original VN1 research."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import lightgbm as lgb

H=13
R=40
LR=.07
PARAMS=dict(objective="regression",verbosity=-1,num_leaves=15,max_depth=4,
    min_data_in_leaf=20,num_threads=1,force_col_wise=True,deterministic=True,
    seed=42,feature_pre_filter=False)
CHALLENGERS=("ts25","ts_gmm16")

def features(past,ids):
    a=np.asarray(past,dtype=float)
    ids=np.asarray(ids,dtype=float)
    if a.ndim!=2 or a.shape[1]<28 or ids.shape!=(len(a),3):
        raise ValueError("Invalid history or VN1 keys")
    if not np.isfinite(a).all() or (a<0).any() or not np.isfinite(ids).all():
        raise ValueError("Invalid values")
    o=a.shape[1]-1
    a=a[:,-28:]
    return np.column_stack([ids,np.full(len(a),o),np.full(len(a),np.sin(2*np.pi*o/52)),
        np.full(len(a),np.cos(2*np.pi*o/52)),*[a[:,-k] for k in (1,2,3,4,8,13,26)],
        *[a[:,-k:].mean(1) for k in (4,8,13,26)],a[:,-13:].std(1),
        a[:,-26:].std(1),(a==0).mean(1),np.ones(len(a))]).astype("float32")

def bank(past,ids):
    n=past.shape[1]
    origins=tuple(e for e in range(31,n-H+1,3))
    if not origins or max(origins)+H>n: raise ValueError("Insufficient mature labels")
    A=np.vstack([features(past[:,:e],ids) for e in origins])
    Y=np.vstack([past[:,e:e+H] for e in origins]).astype(float)
    return A,Y,features(past,ids),origins

def vector(A,Y,B,rounds=R,*,fast_leaf=False):
    if fast_leaf:
        from vn1_fast_leaf import leaf_indices
    base=Y.mean(0)
    F=np.broadcast_to(base,Y.shape).copy()
    G=np.broadcast_to(base,(len(B),Y.shape[1])).copy()
    ds=lgb.Dataset(A,label=np.zeros(len(A)),params=PARAMS,free_raw_data=False).construct()
    trees=[];values=[]
    for _ in range(rounds):
        E=Y-F
        _,q=np.linalg.eigh(E.T@E)
        ds.set_label((E@q[:,-1]).astype("float32"))
        tree=lgb.train(dict(PARAMS,learning_rate=1.,boost_from_average=False),ds,1,keep_training_booster=fast_leaf)
        text=tree.model_to_string()
        if fast_leaf:
            a=leaf_indices(text,A,tree);b=leaf_indices(text,B,tree)
        else:
            a=tree.predict(A,pred_leaf=True,num_threads=1).reshape(-1).astype(int)
            b=tree.predict(B,pred_leaf=True,num_threads=1).reshape(-1).astype(int)
        n=int(a.max())+1
        counts=np.bincount(a,minlength=n)
        v=np.column_stack([np.bincount(a,weights=E[:,j],minlength=n) for j in range(Y.shape[1])])
        v*=LR/np.maximum(counts[:,None],1)
        F+=v[a];G+=v[b]
        trees.append(text);values.append(v.tolist())
    model=dict(base=base.tolist(),trees=trees,values=values)
    np.testing.assert_array_equal(reload_vector(model,B),G)
    return G,model

def reload_vector(model,B):
    p=np.broadcast_to(model["base"],(len(B),len(model["base"]))).copy()
    for s,v in zip(model["trees"],model["values"]):
        leaf=lgb.Booster(model_str=s).predict(B,pred_leaf=True,num_threads=1).reshape(-1).astype(int)
        p+=np.asarray(v)[leaf]
    return p

def fit_experts(past,ids,rounds=R,*,fast_leaf=False):
    tick=time.monotonic()
    A,Y,B,origins=bank(past,ids)
    bank_seconds=time.monotonic()-tick
    identity=hashlib.sha256(A.tobytes()+Y.tobytes()+B.tobytes()).hexdigest()
    tick=time.monotonic()
    direct=[];direct_models=[]
    for j in range(H):
        m=lgb.train(dict(PARAMS,learning_rate=LR),lgb.Dataset(A,label=Y[:,j],params=PARAMS),rounds)
        s=m.model_to_string();p=m.predict(B,num_threads=1)
        np.testing.assert_array_equal(p,lgb.Booster(model_str=s).predict(B,num_threads=1))
        direct.append(p);direct_models.append(s)
    direct_seconds=time.monotonic()-tick
    tick=time.monotonic()
    parts=[];models=[]
    for j in (0,7):
        p,m=vector(A,Y[:,j:j+7],B,rounds,fast_leaf=fast_leaf)
        parts.append(p);models.append(m)
    result=dict(direct=np.maximum(np.column_stack(direct),0),ts=np.maximum(np.column_stack(parts),0))
    if not all(np.isfinite(p).all() and p.shape==(len(past),H) for p in result.values()):
        raise ValueError("Invalid expert")
    return result,dict(direct=direct_models,ts=models),dict(train_origins=origins,train_rows=len(A),
        bank_sha256=identity,bank_seconds=bank_seconds,direct_seconds=direct_seconds,
        vector_seconds=time.monotonic()-tick,rounds=rounds,lightgbm=lgb.__version__)

def anchored(c,p,active):
    """Preserve incumbent weekly volume in the modifiable pool; leave dormant unchanged."""
    c=np.asarray(c,dtype=float);p=np.asarray(p,dtype=float);m=np.asarray(active,dtype=bool)
    if c.shape!=p.shape or c.ndim!=2 or c.shape[1]!=H or m.shape!=(len(c),):
        raise ValueError("Invalid anchor shape")
    if not np.isfinite(c).all() or not np.isfinite(p).all() or (c<0).any() or (p<0).any():
        raise ValueError("Invalid anchor values")
    out=c.copy()
    if m.any():
        desired=c[m].sum(0);got=p[m].sum(0)
        q=np.divide(p[m]*desired,got,out=c[m].copy(),where=got>0)
        out[m]=.75*c[m]+.25*q
        np.testing.assert_allclose(out[m].sum(0),desired,rtol=1e-12,atol=1e-7)
    return out

class ExpertLane:
    """Keep every original route; compare matched direct/vector additions."""
    def __init__(self,ids,output,*,fast_leaf=False):
        self.fast_leaf=fast_leaf
        from vn1_soft_gmm_fast import FastLane
        self.control=FastLane()
        self.candidates=self.control.candidates+("direct25","direct_gmm16")+CHALLENGERS
        self.ids=np.asarray(ids,dtype=float);self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=False)
        self.history={"direct":[],"ts":[]};self.pending=None;self.diagnostics={}
    def predict(self,past,experts,origin):
        import vn1_cluster_adaptive as hard
        import vn1_soft_gmm as soft
        if past.shape[1]!=origin:raise ValueError("Origin mismatch")
        if self.pending is not None:raise ValueError("Previous prediction not observed")
        if any(r["origin"]+H>origin for r in self.history["ts"]):
            raise ValueError("Immature labels")
        out=self.control.predict(past,experts,origin)
        current=hard.features(past)
        active=current[1]
        forecast,models,receipt=fit_experts(past,self.ids,fast_leaf=self.fast_leaf)
        # Exact same memberships and options for both new lanes.
        labels=None;earlier=None
        if self.history["ts"]:
            pp,p=soft.assign_probabilities([r["features"] for r in self.history["ts"]],current,16)
            earlier=[soft.to_labels(a) for a in pp];labels=soft.to_labels(p)
        base_pred=self.control.pending["pred"]
        self.pending={}
        routes={}
        for name in ("direct","ts"):
            expert=anchored(base_pred["incumbent"],forecast[name],active)
            pred={**base_pred,"new_expert25":expert}
            out[name+"25"]=expert
            if labels is None:
                out[name+"_gmm16"]=base_pred["incumbent"].copy()
                routes[name]={}
            else:
                stats=hard.error_stats(self.history[name],earlier,16,origin)
                w=hard.fit_routes(stats,hard.BLOCKS,16)
                out[name+"_gmm16"]=hard.apply(labels,pred,w,hard.BLOCKS)
                routes[name]=w
            self.pending[name]=dict(origin=origin,features=current,pred=pred)
        mp=self.output/f"models-{origin}.json"
        mp.write_text(json.dumps(models,separators=(",",":")))
        fp=self.output/f"predictions-{origin}.npz"
        np.savez_compressed(fp,keys=self.ids,**forecast,**{k:out[k] for k in ("direct25","direct_gmm16",*CHALLENGERS)})
        receipt.update(model_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),
            predictions_sha256=hashlib.sha256(fp.read_bytes()).hexdigest(),routes=routes,
            origin=origin,series=len(past))
        self.diagnostics[str(origin)]=receipt
        (self.output/"progress.json").write_text(json.dumps(self.diagnostics,indent=2))
        return out
    def observe(self,origin,truth):
        if self.pending is None:raise ValueError("Prediction missing")
        self.control.observe(origin,truth)
        for name in ("direct","ts"):
            if self.pending[name]["origin"]!=origin:raise ValueError("Origin mismatch")
            self.history[name].append(dict(self.pending[name],truth=truth.copy()))
        self.pending=None

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ml-cache",type=Path,required=True)
    p.add_argument("--cache-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--fast-leaf",action="store_true")
    args=p.parse_args()
    from vn1_from_scratch import read_sales,KEYS
    from vn1_cached_ensemble_replay import benchmark
    from vn1_soft_gmm import apply_gate
    if args.output.exists():raise FileExistsError(args.output)
    data=read_sales(Path("Phase 0 - Sales.csv"))
    if len(data)!=15053 or data[KEYS].duplicated().any():raise ValueError("Full catalogue required")
    lane=ExpertLane(data[KEYS],args.output,fast_leaf=args.fast_leaf)
    result=apply_gate(benchmark(data,args.cache_dir,cluster=lane,ml_root=args.ml_cache),challengers=CHALLENGERS)
    result["ts_diagnostics"]=lane.diagnostics
    result["new_expert_fits"]=len(lane.diagnostics)*15
    result["existing_expert_fit_calls"]=result.pop("model_fit_calls")
    result["promotion"]="exploratory only; no promotion"
    (args.output/"result.json").write_text(json.dumps(result,indent=2))
    print("VN1_TS_RESULT="+json.dumps({k:v for k,v in result.items() if k not in ("diagnostics","ts_diagnostics","ml_cache")}),flush=True)
if __name__=="__main__":main()
