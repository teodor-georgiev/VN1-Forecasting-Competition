"""Demand-shape clustering with forward-only, regularized VN1 routing."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import vn1_joint_foundation_ensemble as joint
from vn1_from_scratch import HORIZON,read_sales

WEEKLY=joint.WEEKLY
BLOCKS=joint.BLOCKS
CONFIGS=tuple((a,k) for a in ("kmeans","gmm") for k in (4,8,12,16,24))
CANDIDATES=tuple(f"{a}{k}_{b}" for a,k in CONFIGS for b in ("block","weekly"))
DEFAULT=("incumbent",0.)
def features(y):
    y=np.asarray(y,dtype=float)
    if y.ndim!=2 or y.shape[1]<65 or not np.isfinite(y).all() or (y<0).any():
        raise ValueError("Invalid history")
    m=joint.adaptive.matrix._regimes(y)!=4
    cols=[]
    for w in (4,13,26,52):
        a=y[:,-w:]
        mean=a.mean(1);sd=a.std(1);nz=(a>0).sum(1)
        cols.extend((np.log1p(mean),nz/w,np.log1p(a.sum(1)/np.maximum(nz,1)),
                     np.log1p(sd/np.maximum(mean,.1)),np.log1p(w/np.maximum(nz,1))))
    for lag in (1,4,13,26,52):
        a=y[:,lag:];b=y[:,:-lag]
        a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
        cols.append(np.sum(a*b,1)/np.maximum(1e-8,np.sqrt(np.sum(a*a,1)*np.sum(b*b,1))))
    for w in (4,13,26):
        cols.append(np.clip(np.log((1+y[:,-w:].mean(1))/(1+y[:,-2*w:-w].mean(1))),-4,4))
    cols.append(np.where((y>0).any(1),np.argmax(y[:,::-1]>0,axis=1),y.shape[1])/y.shape[1])
    return np.column_stack(cols),m

def assign_clusters(previous,current,algorithm,k):
    # Refit on earlier cutoffs only; transform all earlier and current rows
    # with the SAME fitted scaler and centroids (no cluster-ID drift).
    train=np.concatenate([x[m] for x,m in previous])
    if len(train)<k: raise ValueError("Insufficient clustering history")
    scaler=StandardScaler().fit(train)
    def transform(x): return np.clip(scaler.transform(x),-8,8)
    with threadpool_limits(limits=2):
        model=(KMeans(n_clusters=k,n_init=3,max_iter=100,random_state=2026)
               if algorithm=="kmeans" else GaussianMixture(n_components=k,covariance_type="diag",reg_covar=.001,max_iter=80,random_state=2026))
        model.fit(transform(train))
        def labels(pair):
            x,m=pair
            out=np.full(len(x),-1,dtype=int)
            if m.any(): out[m]=model.predict(transform(x[m]))
            return out
        return [labels(p) for p in previous],labels(current)

def error_stats(records,labels,k,cutoff):
    origins=[r["origin"] for r in records]
    if origins!=sorted(set(origins)) or any(o+HORIZON>cutoff for o in origins):
        raise ValueError("Router requires completed unique historical windows")
    if len(records)!=len(labels): raise ValueError("Invalid labels")
    names=sorted(set(records[0]["pred"])-{"incumbent"})
    strength=(.5,1.) if len(records)>=2 else (.5,)
    opts=[DEFAULT]+[(n,w) for n in names for w in strength]
    ae=np.zeros((len(opts),k,HORIZON));se=np.zeros_like(ae)
    support=np.zeros(k);fold_support=np.zeros(k)
    total_a=total_s=0.
    for r,g in zip(records,labels):
        truth=r["truth"];c=r["pred"]["incumbent"]
        d=c-truth;total_a+=np.abs(d).sum();total_s+=d.sum()
        m=g>=0;gi=g[m]
        n=np.bincount(gi,minlength=k)
        support+=n;fold_support+=n>0
        for i,(name,w) in enumerate(opts):
            delta=d[m] if i==0 else (1-w)*c[m]+w*r["pred"][name][m]-truth[m]
            for j in range(HORIZON):
                ae[i,:,j]+=np.bincount(gi,weights=np.abs(delta[:,j]),minlength=k)
                se[i,:,j]+=np.bincount(gi,weights=delta[:,j],minlength=k)
    return dict(opts=opts,ae=ae,se=se,support=support,fold_support=fold_support,
                total_a=total_a,total_s=total_s,n_folds=len(records))

def fit_routes(stats,blocks,k):
    weekly=blocks==WEEKLY
    minimum=200 if weekly else 100
    shrink=.01 if weekly else .005
    weights={f"{g}:{b}":DEFAULT for g in range(k) for b in range(len(blocks))}
    a=stats["total_a"];s=stats["total_s"];penalty=0.
    opts=stats["opts"];options={}
    for g in range(k):
        for b,(lo,hi) in enumerate(blocks):
            key=f"{g}:{b}"
            if stats["support"][g]<minimum or (weekly and stats["fold_support"][g]<2): continue
            ae=stats["ae"][:,g,lo:hi].sum(1);se=stats["se"][:,g,lo:hi].sum(1)
            if ae[0]<=0: continue
            options[key]=(ae-ae[0],se-se[0],np.array([shrink*w*ae[0] for _,w in opts]))
    for _ in range(3):
        changed=False
        for key,(da,ds,dp) in options.items():
            previous=opts.index(weights[key])
            a-=da[previous];s-=ds[previous];penalty-=dp[previous]
            chosen=int(np.argmin(a+da+np.abs(s+ds)+penalty+dp))
            weights[key]=opts[chosen];changed|=chosen!=previous
            a+=da[chosen];s+=ds[chosen];penalty+=dp[chosen]
        if not changed: break
    return weights

def apply(labels,pred,weights,blocks):
    c=pred["incumbent"];out=c.copy()
    for g in np.unique(labels[labels>=0]):
        m=labels==g
        for b,(lo,hi) in enumerate(blocks):
            name,w=weights.get(f"{g}:{b}",DEFAULT)
            if w: out[m,lo:hi]=(1-w)*c[m,lo:hi]+w*pred[name][m,lo:hi]
    if not np.isfinite(out).all() or (out<0).any(): raise ValueError("Invalid output")
    return out

class ClusterLane:
    candidates=CANDIDATES
    def __init__(self):
        self.history=[];self.pending=None;self.diagnostics={}
    def predict(self,past,experts,origin):
        current=features(past)
        # Foundation candidates occur twice in the existing regime router;
        # remove exact duplicate names, retain all ML and distinct foundation blends.
        pred={k:v for k,v in experts.items() if not (k.startswith("int_") and
              k.replace("int_","high_",1) in experts)}
        self.pending=dict(origin=origin,features=current,pred=pred)
        out={}
        if not self.history:
            self.diagnostics[str(origin)]={"fallback":"no completed OOF"}
            return {k:pred["incumbent"].copy() for k in CANDIDATES}
        diag={}
        for algo,k in CONFIGS:
            earlier,labels=assign_clusters([r["features"] for r in self.history],current,algo,k)
            stats=error_stats(self.history,earlier,k,origin)
            wb=fit_routes(stats,BLOCKS,k)
            ww=fit_routes(stats,WEEKLY,k) if len(self.history)>=2 else None
            key=f"{algo}{k}"
            out[key+"_block"]=apply(labels,pred,wb,BLOCKS)
            out[key+"_weekly"]=apply(labels,pred,ww,WEEKLY) if ww is not None else out[key+"_block"]
            diag[key]=dict(cluster_counts=np.bincount(labels[labels>=0],minlength=k).tolist(),
                block_routes=wb,weekly_routes=ww)
        self.diagnostics[str(origin)]=diag
        return out
    def observe(self,origin,truth):
        if self.pending is None or self.pending["origin"]!=origin: raise ValueError("Prediction missing")
        self.history.append(dict(self.pending,truth=truth.copy()))
        self.pending=None

def main():
    p=argparse.ArgumentParser();p.add_argument("--cache-dir",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    data=read_sales(Path("Phase 0 - Sales.csv"))
    if len(data)!=15053: raise ValueError("Full catalogue required")
    lane=ClusterLane()
    from vn1_cluster_benchmark import benchmark
    result=benchmark(data,a.cache_dir,cluster=lane)
    result["cluster_diagnostics"]=lane.diagnostics
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    # Keep logs small; full routes available in the artifact.
    print("VN1_CLUSTER_RESULT="+json.dumps({k:v for k,v in result.items() if k not in ("diagnostics","cluster_diagnostics")}),flush=True)
if __name__=="__main__": main()
