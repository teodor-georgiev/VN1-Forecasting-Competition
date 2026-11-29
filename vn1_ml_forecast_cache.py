"""Persistent, causal VN1 ML forecast cache; warm mode fails closed, never fits."""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path
import tempfile
import numpy as np
from vn1_from_scratch import KEYS,HORIZON,read_sales
import vn1_high_volume_specialist as high
import vn1_weekly_intermittent as intermittent

base=high.base
matrix=high.matrix
OPTIONS=dict(trees=160,activity_trees=100,client_cap=16)
ORIGINS=(*base.TRAIN_EVAL_ORIGINS,base.HOLDOUT_ORIGIN)
SCHEMA=1

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":")).encode()

def producer_identity():
    root=Path(__file__).resolve().parent
    pending=["vn1_high_volume_specialist","vn1_weekly_intermittent","vn1_from_scratch"]
    sources={Path(__file__).name:sha(__file__)}
    while pending:
        name=pending.pop()
        p=root/(name+".py")
        if p.name in sources: continue
        if not p.is_file(): raise ValueError("Missing producer dependency "+name)
        sources[p.name]=sha(p)
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8-sig"))):
            if isinstance(node,ast.Import):
                pending.extend(a.name for a in node.names if a.name.startswith("vn1_"))
            elif isinstance(node,ast.ImportFrom) and node.module and node.module.startswith("vn1_"):
                pending.append(node.module)
    packages=sorted({d.metadata["Name"].lower():d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}.items())
    return dict(schema=SCHEMA,source_sha256=sources,requirements_sha256={
        n:sha(root/n) for n in ("requirements-vn1.txt","requirements-vn1-specialists.txt")},
        dependencies=[list(p) for p in packages],python=platform.python_version(),
        platform=platform.system(),machine=platform.machine(),
        threads={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")},
        options=OPTIONS,high_iterations=300,origins=list(ORIGINS),horizon=HORIZON)

def identity(data,origin,producer):
    if origin<1 or data.shape[1]<len(KEYS)+origin: raise ValueError("Incomplete history")
    past=data.iloc[:,:len(KEYS)+origin]
    keys=hashlib.sha256(past[KEYS].to_csv(index=False).encode()).hexdigest()
    y=np.ascontiguousarray(past.iloc[:,len(KEYS):].to_numpy(dtype="<f8"))
    return dict(schema=SCHEMA,origin=int(origin),horizon=HORIZON,series=len(past),
        columns=[str(c) for c in past.columns],keys_sha256=keys,
        past_sha256=hashlib.sha256(y.tobytes()).hexdigest(),producer_sha256=hashlib.sha256(canonical(producer)).hexdigest())

def validate(pred,n):
    if "incumbent" not in pred: raise ValueError("Missing incumbent")
    for k,v in pred.items():
        if k!="incumbent" and not k.startswith(("high_","int_")): raise ValueError("Invalid expert name")
        if v.shape!=(n,HORIZON) or v.dtype.kind not in "fiu" or not np.isfinite(v).all() or (v<0).any():
            raise ValueError("Invalid expert prediction "+k)

def atomic_json(path,value):
    fd,tmp=tempfile.mkstemp(prefix=".receipt-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f: f.write(canonical(value))
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

class ForecastCache:
    def __init__(self,root,producer,*,build=False):
        self.root=Path(root);self.producer=producer;self.build=build
        self.hits=0;self.builds=0;self.fit_seconds=0.;self.load_seconds=0.;self.write_seconds=0.
        self.receipts={}
    def get(self,data,origin,builder=None):
        meta=identity(data,origin,self.producer)
        path=self.root/f"origin-{origin}.npz";receipt=self.root/f"origin-{origin}.json"
        if path.exists() or receipt.exists():
            tick=time.monotonic()
            if not path.is_file() or not receipt.is_file() or path.is_symlink() or receipt.is_symlink():
                raise ValueError("Incomplete cache publication")
            r=json.loads(receipt.read_text())
            if r["identity"]!=meta: raise ValueError("Cache identity mismatch")
            if r["sha256"]!=sha(path): raise ValueError("Cache checksum mismatch")
            with np.load(path,allow_pickle=False) as f:
                pred={k:f[k] for k in f.files}
            validate(pred,len(data))
            if sorted(pred)!=r["experts"]: raise ValueError("Cache expert manifest mismatch")
            self.hits+=1;self.load_seconds+=time.monotonic()-tick
            self.receipts[str(origin)]=r
            return pred
        if not self.build or builder is None: raise FileNotFoundError("Required forecast cache "+str(path))
        tick=time.monotonic()
        pred=builder();elapsed=time.monotonic()-tick
        validate(pred,len(data))
        self.root.mkdir(parents=True,exist_ok=True)
        tick=time.monotonic()
        fd,tmp=tempfile.mkstemp(prefix=".forecast-",suffix=".npz",dir=self.root)
        os.close(fd)
        try:
            np.savez_compressed(tmp,**pred)
            # Round-trip verify exact numeric values before atomic publication.
            with np.load(tmp,allow_pickle=False) as f:
                if set(f.files)!=set(pred): raise ValueError("Archive manifest mismatch")
                for k,v in pred.items(): np.testing.assert_array_equal(f[k],v)
            r=dict(identity=meta,sha256=sha(tmp),experts=sorted(pred),build_seconds=elapsed,
                bytes=Path(tmp).stat().st_size)
            if path.exists() or receipt.exists(): raise ValueError("Cache already published")
            os.replace(tmp,path);atomic_json(receipt,r)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
        self.builds+=1;self.fit_seconds+=elapsed;self.write_seconds+=time.monotonic()-tick
        self.receipts[str(origin)]=r
        return pred
    def report(self):
        return dict(hits=self.hits,builds=self.builds,fit_seconds=self.fit_seconds,load_seconds=self.load_seconds,
            write_seconds=self.write_seconds,original_fit_seconds=sum(r["build_seconds"] for r in self.receipts.values()),
            bytes=sum(r["bytes"] for r in self.receipts.values()),folds=self.receipts)

class Producer:
    def __init__(self,data):
        self.data=data;self.y=base._history_matrix(data);self.ids=data[KEYS].reset_index(drop=True)
        self.champ_cache={};self.hc={};self.ic={}
        self.champion_calls=0;self.high_calls=0;self.intermittent_calls=0
    def forecast(self,o):
        data=self.data;y=self.y;ids=self.ids
        prior=base.completed_oof_origins(o)
        for t in (*prior,o):
            if t not in self.champ_cache:
                self.champ_cache[t],_=base.champion_forecast(data.iloc[:,:len(KEYS)+t],**OPTIONS)
                self.champion_calls+=1
        def control_at(t):
            c=self.champ_cache[t]
            r=intermittent.completed_bias_records(y,t,self.champ_cache)
            return matrix.persistent.candidate_forecasts(data.iloc[:,:len(KEYS)+t],c,r)[0]["group_unscaled25"] if r else c
        for t in prior:
            if t not in self.hc: self.hc[t]=high.record(y[:,:o],ids,t,control_at(t))
        c=control_at(o);past=y[:,:o]
        hp,_=high.forecasts(past,ids,c,[self.hc[t] for t in prior],iterations=300)
        self.high_calls+=1
        ip,_=intermittent.forecasts(past,ids,c,feature_cache=self.ic)
        self.intermittent_calls+=1
        experts={"incumbent":c}
        experts.update({"high_"+k:v for k,v in hp.items() if k!="incumbent"})
        experts.update({"int_"+k:v for k,v in ip.items() if k!="incumbent"})
        return experts
    def report(self):
        return dict(champion_calls=self.champion_calls,high_calls=self.high_calls,intermittent_calls=self.intermittent_calls)

def build_cache(data,root):
    tick=time.monotonic()
    p=Producer(data);producer=producer_identity()
    cache=ForecastCache(root,producer,build=True)
    for o in ORIGINS:
        cache.get(data,o,lambda o=o:p.forecast(o))
        print("VN1_ML_CACHE_FOLD",o,cache.receipts[str(o)]["build_seconds"],flush=True)
    manifest=dict(producer=producer,producer_revision=os.environ.get("GITHUB_SHA"),origins=list(ORIGINS),
        cache=cache.report(),calls=p.report(),wall_seconds=time.monotonic()-tick)
    atomic_json(Path(root)/"manifest.json",manifest)
    return manifest

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--ml-cache",type=Path,required=True)
    args=parser.parse_args()
    data=read_sales(Path("Phase 0 - Sales.csv"))
    if len(data)!=15053: raise ValueError("Full catalogue required")
    result=build_cache(data,args.ml_cache)
    print("VN1_ML_CACHE_RESULT="+json.dumps({k:v for k,v in result.items() if k!="producer"}),flush=True)
if __name__=="__main__": main()
