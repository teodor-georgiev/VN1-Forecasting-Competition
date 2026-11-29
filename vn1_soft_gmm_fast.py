"""Reuse immutable, completed-fold expert errors across cluster candidates."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import vn1_soft_gmm as reference
from vn1_from_scratch import HORIZON,read_sales

hard=reference.hard

class ErrorCache:
    def __init__(self):
        self.entries={}
        self.builds=0
        self.build_seconds=0.
        self.aggregate_seconds=0.
    def add_completed(self,r,cutoff):
        o=r["origin"]
        if o+HORIZON>cutoff: raise ValueError("Cache requires completed windows")
        if o in self.entries:
            if self.entries[o]["record"] is not r: raise ValueError("Cache record identity mismatch")
            return
        tick=time.monotonic()
        c=np.asarray(r["pred"]["incumbent"])
        truth=np.asarray(r["truth"])
        names=sorted(set(r["pred"])-{"incumbent"})
        if c.shape!=truth.shape or c.ndim!=2 or c.shape[1]!=HORIZON:
            raise ValueError("Invalid cache shape")
        opts=[hard.DEFAULT]+[(n,w) for n in names for w in (.5,1.)]
        signed=np.empty((len(c),len(opts)*HORIZON))
        absolute=np.empty_like(signed)
        base=c-truth
        for i,(name,w) in enumerate(opts):
            # Preserve the reference arithmetic exactly for soft routing.
            d=base if i==0 else base+w*(r["pred"][name]-c)
            signed[:,i*HORIZON:(i+1)*HORIZON]=d
            absolute[:,i*HORIZON:(i+1)*HORIZON]=np.abs(d)
        signed.setflags(write=False);absolute.setflags(write=False)
        self.entries[o]=dict(record=r,opts=opts,signed=signed,absolute=absolute,
            total_a=float(np.abs(base).sum()),total_s=float(base.sum()))
        self.builds+=1;self.build_seconds+=time.monotonic()-tick

    def _entries(self,records,cutoff):
        origins=[r["origin"] for r in records]
        if not origins or origins!=sorted(set(origins)) or any(o+HORIZON>cutoff for o in origins):
            raise ValueError("Cache requires completed unique historical windows")
        entries=[]
        for r in records:
            self.add_completed(r,cutoff)
            entries.append(self.entries[r["origin"]])
        opts=entries[0]["opts"]
        if any(e["opts"]!=opts for e in entries): raise ValueError("Cache expert identity mismatch")
        # Only half-strength routes are admissible with a single earlier fold.
        indices=np.arange(len(opts)) if len(records)>=2 else np.r_[0,np.arange(1,len(opts),2)]
        return entries,[opts[i] for i in indices],indices

    def soft_stats(self,records,probabilities,k,cutoff):
        entries,opts,indices=self._entries(records,cutoff)
        if len(entries)!=len(probabilities): raise ValueError("Invalid records")
        tick=time.monotonic()
        ae=np.zeros((len(opts),k,HORIZON));se=np.zeros_like(ae)
        support=np.zeros(k);fold_support=np.zeros(k)
        with threadpool_limits(limits=2):
            for e,p in zip(entries,probabilities):
                if p.shape!=(len(e["signed"]),k) or (p<0).any() or not np.isfinite(p).all():
                    raise ValueError("Invalid probabilities")
                mass=p.sum(0);support+=mass;fold_support+=mass>=1.
                pt=np.ascontiguousarray(p.T)
                # Two BLAS calls replace one pair of calls per expert/strength.
                a=(pt@e["absolute"]).reshape(k,-1,HORIZON).transpose(1,0,2)
                s=(pt@e["signed"]).reshape(k,-1,HORIZON).transpose(1,0,2)
                ae+=a[indices];se+=s[indices]
        self.aggregate_seconds+=time.monotonic()-tick
        return dict(opts=opts,ae=ae,se=se,support=support,fold_support=fold_support,
            total_a=sum(e["total_a"] for e in entries),total_s=sum(e["total_s"] for e in entries),n_folds=len(records))

    def hard_stats(self,records,labels,k,cutoff):
        # Original hard scorer uses (1-w)*c+w*p-truth, unlike soft stats.
        # Keep its exact arithmetic: do not substitute a rounded equivalent
        # when selecting discrete routes with near-tied scores.
        self._entries(records,cutoff)
        return hard.error_stats(records,labels,k,cutoff)

    def receipt(self):
        return dict(error_builds=self.builds,build_seconds=self.build_seconds,
            aggregate_seconds=self.aggregate_seconds,
            cache_bytes=sum(e["signed"].nbytes+e["absolute"].nbytes for e in self.entries.values()))

class FastLane(reference.SoftLane):
    def __init__(self):
        super().__init__()
        self.cache=ErrorCache()
        self.router_seconds=0.
        self.clustering_seconds=0.
    def predict(self,past,experts,origin):
        tick=time.monotonic()
        current=hard.features(past)
        pred={k:v for k,v in experts.items() if not (k.startswith("int_") and
              k.replace("int_","high_",1) in experts)}
        self.pending=dict(origin=origin,features=current,pred=pred)
        if not self.history:
            self.diagnostics[str(origin)]={"fallback":"no completed OOF"}
            return {k:pred["incumbent"].copy() for k in self.candidates}
        previous=[r["features"] for r in self.history]
        out={};diag={};weekly=len(self.history)>=2
        for algo,k in hard.CONFIGS:
            stage=time.monotonic()
            if algo=="gmm":
                earlier,p=reference.assign_probabilities(previous,current,k)
                old=[reference.to_labels(a) for a in earlier];labels=reference.to_labels(p)
            else:
                old,labels=hard.assign_clusters(previous,current,algo,k)
            self.clustering_seconds+=time.monotonic()-stage
            stats=hard.error_stats(self.history,old,k,origin)
            wb=hard.fit_routes(stats,reference.BLOCKS,k)
            ww=hard.fit_routes(stats,reference.WEEKLY,k) if weekly else None
            key=f"{algo}{k}"
            out[key+"_block"]=hard.apply(labels,pred,wb,reference.BLOCKS)
            out[key+"_weekly"]=hard.apply(labels,pred,ww,reference.WEEKLY) if weekly else out[key+"_block"]
            diag[key]=dict(cluster_counts=np.bincount(labels[labels>=0],minlength=k).tolist(),
                block_routes=wb,weekly_routes=ww)
            if algo!="gmm": continue
            key=f"transfer_gmm{k}"
            out[key+"_block"]=reference.apply_soft(p,pred,wb,reference.BLOCKS)
            out[key+"_weekly"]=reference.apply_soft(p,pred,ww,reference.WEEKLY) if weekly else out[key+"_block"]
            for t in reference.TEMPS:
                q=reference.temper(p,t);hist=[reference.temper(a,t) for a in earlier]
                ss=self.cache.soft_stats(self.history,hist,k,origin)
                sb=hard.fit_routes(ss,reference.BLOCKS,k)
                sw=hard.fit_routes(ss,reference.WEEKLY,k) if weekly else None
                key=f"soft_gmm{k}_t{int(t)}"
                out[key+"_block"]=reference.apply_soft(q,pred,sb,reference.BLOCKS)
                out[key+"_weekly"]=reference.apply_soft(q,pred,sw,reference.WEEKLY) if weekly else out[key+"_block"]
                m=q.sum(1)>0
                diag[key]=dict(expected_cluster_sizes=q.sum(0).tolist(),
                    mean_max_probability=float(q[m].max(1).mean()) if m.any() else 0.,
                    block_routes=sb,weekly_routes=sw)
        self.diagnostics[str(origin)]=diag
        self.router_seconds+=time.monotonic()-tick
        return out

def pilot():
    # Matched synthetic, full-catalogue-sized expert arrays; no real target reuse.
    rng=np.random.default_rng(2026)
    n=15053
    c=rng.uniform(0,40,(n,HORIZON))
    records=[]
    for o in (118,131,144):
        pred={"incumbent":c}
        for i in range(24):
            pred["expert"+str(i)]=np.maximum(c+rng.normal(0,6,c.shape),0.)
        records.append(dict(origin=o,pred=pred,truth=rng.poisson(c).astype(float)))
    queries=[(k,[rng.dirichlet(np.ones(k),n) for _ in records]) for k in reference.KS for t in reference.TEMPS]
    tick=time.monotonic()
    expected=[reference.soft_stats(records,p,k,157) for k,p in queries]
    old=time.monotonic()-tick
    cache=ErrorCache()
    tick=time.monotonic()
    actual=[cache.soft_stats(records,p,k,157) for k,p in queries]
    new=time.monotonic()-tick
    for a,b in zip(actual,expected):
        for key in ("ae","se","support","fold_support","total_a","total_s"):
            np.testing.assert_allclose(a[key],b[key],rtol=1e-12,atol=1e-7)
        for blocks in (reference.BLOCKS,reference.WEEKLY):
            assert hard.fit_routes(a,blocks,a["ae"].shape[1])==hard.fit_routes(b,blocks,b["ae"].shape[1])
    return dict(rows=n,experts=24,folds=3,queries=len(queries),
        reference_seconds=old,optimized_seconds=new,speedup=old/max(new,1e-9),
        parity=True,**cache.receipt())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    if args.pilot:
        result=pilot()
    else:
        if args.cache_dir is None: raise ValueError("Foundation cache required")
        data=read_sales(Path("Phase 0 - Sales.csv"))
        if len(data)!=15053: raise ValueError("Full catalogue required")
        from vn1_cluster_benchmark import benchmark
        lane=FastLane()
        result=reference.apply_gate(benchmark(data,args.cache_dir,cluster=lane))
        result["cluster_diagnostics"]=lane.diagnostics
        result["speed"]={**lane.cache.receipt(),"router_seconds":lane.router_seconds,
                         "clustering_seconds":lane.clustering_seconds}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print("VN1_FAST_RESULT="+json.dumps({k:v for k,v in result.items() if k not in ("diagnostics","cluster_diagnostics")}),flush=True)
if __name__=="__main__": main()
