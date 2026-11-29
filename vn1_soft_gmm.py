"""Soft posterior routing atop frozen VN1 experts; no target-period features."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import vn1_cluster_adaptive as hard
from vn1_from_scratch import read_sales,HORIZON

BLOCKS=hard.BLOCKS
WEEKLY=hard.WEEKLY
KS=(4,8,12,16,24)
TEMPS=(1.,2.)
SOFT=tuple(f"soft_gmm{k}_t{int(t)}_{b}" for k in KS for t in TEMPS for b in ("block","weekly"))
TRANSFER=tuple(f"transfer_gmm{k}_{b}" for k in KS for b in ("block","weekly"))
CANDIDATES=hard.CANDIDATES+SOFT+TRANSFER

def temper(p,t):
    p=np.asarray(p,dtype=float)
    if t<=0 or p.ndim!=2 or not np.isfinite(p).all() or (p<0).any():
        raise ValueError("Invalid responsibilities")
    if t==1.: return p.copy()
    q=p**(1./t)
    mass=q.sum(1,keepdims=True)
    return np.divide(q,mass,out=np.zeros_like(q),where=mass>0)

def assign_probabilities(previous,current,k):
    train=np.concatenate([x[m] for x,m in previous])
    if len(train)<k: raise ValueError("Insufficient clustering history")
    scaler=StandardScaler().fit(train)
    def transform(x): return np.clip(scaler.transform(x),-8,8)
    with threadpool_limits(limits=2):
        model=GaussianMixture(n_components=k,covariance_type="diag",reg_covar=.001,max_iter=80,random_state=2026)
        model.fit(transform(train))
        def resp(pair):
            x,m=pair
            out=np.zeros((len(x),k))
            if m.any(): out[m]=model.predict_proba(transform(x[m]))
            return out
        return [resp(p) for p in previous],resp(current)

def to_labels(p):
    return np.where(p.sum(1)>0,p.argmax(1),-1)

def apply_soft(p,pred,weights,blocks):
    c=pred["incumbent"]
    if p.ndim!=2 or len(p)!=len(c) or not np.isfinite(p).all() or (p<0).any():
        raise ValueError("Invalid responsibilities")
    mass=p.sum(1)
    if not np.all(np.isclose(mass,1.)|np.isclose(mass,0.)):
        raise ValueError("Responsibilities must sum to one or zero")
    out=c.copy()
    for b,(lo,hi) in enumerate(blocks):
        # Aggregate identical expert names before applying their forecast deltas.
        coeff={}
        for g in range(p.shape[1]):
            name,w=weights.get(f"{g}:{b}",hard.DEFAULT)
            if w:
                if not 0<=w<=1: raise ValueError("Invalid route weight")
                if name not in coeff: coeff[name]=np.zeros(len(c))
                coeff[name]+=p[:,g]*w
        for name,w in coeff.items():
            out[:,lo:hi]+=w[:,None]*(pred[name][:,lo:hi]-c[:,lo:hi])
    if not np.isfinite(out).all() or (out < -1e-8).any(): raise ValueError("Invalid forecast")
    return np.maximum(out,0.)

def soft_stats(records,probabilities,k,cutoff):
    """Posterior-weighted error surrogate. Final predictions scored by exact VN1."""
    origins=[r["origin"] for r in records]
    if origins!=sorted(set(origins)) or any(o+HORIZON>cutoff for o in origins):
        raise ValueError("Router requires completed unique historical windows")
    if len(records)!=len(probabilities) or not records: raise ValueError("Invalid records")
    names=sorted(set(records[0]["pred"])-{"incumbent"})
    strength=(.5,1.) if len(records)>=2 else (.5,)
    opts=[hard.DEFAULT]+[(n,w) for n in names for w in strength]
    ae=np.zeros((len(opts),k,HORIZON));se=np.zeros_like(ae)
    support=np.zeros(k);fold_support=np.zeros(k)
    total_a=total_s=0.
    with threadpool_limits(limits=2):
        for r,p in zip(records,probabilities):
            truth=r["truth"];c=r["pred"]["incumbent"]
            if p.shape!=(len(c),k) or (p<0).any() or not np.isfinite(p).all():
                raise ValueError("Invalid probabilities")
            d=c-truth;total_a+=np.abs(d).sum();total_s+=d.sum()
            mass=p.sum(0);support+=mass
            fold_support+=mass>=1.
            pt=np.ascontiguousarray(p.T)
            for i,(name,w) in enumerate(opts):
                delta=d if i==0 else d+w*(r["pred"][name]-c)
                ae[i]+=pt@np.abs(delta)
                se[i]+=pt@delta
    return dict(opts=opts,ae=ae,se=se,support=support,fold_support=fold_support,
                total_a=total_a,total_s=total_s,n_folds=len(records))

class SoftLane(hard.ClusterLane):
    candidates=CANDIDATES
    def predict(self,past,experts,origin):
        current=hard.features(past)
        pred={k:v for k,v in experts.items() if not (k.startswith("int_") and
              k.replace("int_","high_",1) in experts)}
        self.pending=dict(origin=origin,features=current,pred=pred)
        if not self.history:
            self.diagnostics[str(origin)]={"fallback":"no completed OOF"}
            return {k:pred["incumbent"].copy() for k in CANDIDATES}
        previous=[r["features"] for r in self.history]
        out={};diag={}
        weekly=len(self.history)>=2
        for algo,k in hard.CONFIGS:
            if algo=="gmm":
                earlier,p=assign_probabilities(previous,current,k)
                old=[to_labels(a) for a in earlier];labels=to_labels(p)
            else:
                old,labels=hard.assign_clusters(previous,current,algo,k)
            stats=hard.error_stats(self.history,old,k,origin)
            wb=hard.fit_routes(stats,BLOCKS,k)
            ww=hard.fit_routes(stats,WEEKLY,k) if weekly else None
            key=f"{algo}{k}"
            out[key+"_block"]=hard.apply(labels,pred,wb,BLOCKS)
            out[key+"_weekly"]=hard.apply(labels,pred,ww,WEEKLY) if weekly else out[key+"_block"]
            diag[key]=dict(cluster_counts=np.bincount(labels[labels>=0],minlength=k).tolist(),
                block_routes=wb,weekly_routes=ww)
            if algo!="gmm": continue
            key=f"transfer_gmm{k}"
            out[key+"_block"]=apply_soft(p,pred,wb,BLOCKS)
            out[key+"_weekly"]=apply_soft(p,pred,ww,WEEKLY) if weekly else out[key+"_block"]
            for t in TEMPS:
                q=temper(p,t);hist=[temper(a,t) for a in earlier]
                ss=soft_stats(self.history,hist,k,origin)
                sb=hard.fit_routes(ss,BLOCKS,k)
                sw=hard.fit_routes(ss,WEEKLY,k) if weekly else None
                key=f"soft_gmm{k}_t{int(t)}"
                out[key+"_block"]=apply_soft(q,pred,sb,BLOCKS)
                out[key+"_weekly"]=apply_soft(q,pred,sw,WEEKLY) if weekly else out[key+"_block"]
                m=q.sum(1)>0
                diag[key]=dict(expected_cluster_sizes=q.sum(0).tolist(),
                    mean_max_probability=float(q[m].max(1).mean()) if m.any() else 0.,
                    block_routes=sb,weekly_routes=sw)
        self.diagnostics[str(origin)]=diag
        return out

def apply_gate(result,challengers=SOFT+TRANSFER):
    train=result["training_scores"];hold=result["holdout_scores"];folds=result["fold_scores"]
    controls=tuple(k for k in train if k not in challengers)
    best=min(challengers,key=train.__getitem__)
    cv_control=min(controls,key=train.__getitem__)
    hold_control=min(controls,key=hold.__getitem__)
    cv_origins=tuple(str(o) for o in hard.joint.adaptive.base.TRAIN_EVAL_ORIGINS)
    holdout_origin=str(hard.joint.adaptive.base.HOLDOUT_ORIGIN)
    if set(folds)!=set(cv_origins+(holdout_origin,)):
        raise ValueError("Incomplete CV/holdout fold manifest")
    cv_folds=[folds[o] for o in cv_origins]
    wins={k:sum(f[k]<min(f[c] for c in controls) for f in cv_folds) for k in challengers}
    accepted=(train[best]<=train[cv_control]-.001 and hold[best]<=hold[hold_control]-.001 and wins[best]>=2)
    result.update(training_winner=best,accepted=bool(accepted),selected=best if accepted else "retain_control",
                  soft_fold_wins=wins,strongest_cv_control=cv_control,strongest_holdout_control=hold_control)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    data=read_sales(Path("Phase 0 - Sales.csv"))
    if len(data)!=15053: raise ValueError("Full catalogue required")
    from vn1_cluster_benchmark import benchmark
    lane=SoftLane()
    result=apply_gate(benchmark(data,a.cache_dir,cluster=lane))
    result["cluster_diagnostics"]=lane.diagnostics
    result["temperatures"]=TEMPS
    result["soft_training_objective"]="posterior-weighted error surrogate; exact VN1 evaluation"
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print("VN1_SOFT_RESULT="+json.dumps({k:v for k,v in result.items() if k not in ("diagnostics","cluster_diagnostics")}),flush=True)
if __name__=="__main__": main()
