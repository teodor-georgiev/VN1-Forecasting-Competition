"""Finite numeric leaf fast path: parse once, fused deterministic residual reductions."""
import numpy as np
from numba import njit
from vn1_fast_leaf import traverse
@njit(cache=True)
def leaf_sums(E,a,n):
    counts=np.zeros(n,np.int64);sums=np.zeros((n,E.shape[1]),np.float64)
    for i in range(len(a)):
        k=a[i];counts[k]+=1
        for j in range(E.shape[1]):sums[k,j]+=E[i,j]
    return counts,sums
@njit(cache=True)
def add_leaf(F,a,v):
    for i in range(len(a)):
        for j in range(F.shape[1]):F[i,j]+=v[a[i],j]
class FiniteMatrices:
    def __init__(self,A,B):
        self.A=np.ascontiguousarray(A);self.B=np.ascontiguousarray(B)
        self.finite=np.isfinite(self.A).all() and np.isfinite(self.B).all()
        self.A.setflags(write=False);self.B.setflags(write=False)
    def indices(self,s,m):
        def native():
            return tuple(m.predict(x,pred_leaf=True,num_threads=1).reshape(-1).astype(np.int32) for x in (self.A,self.B))
        if not self.finite or m.num_trees()!=1:return native()
        block=s.split("Tree=0\n",1)
        if len(block)!=2:return native()
        f=dict(l.split("=",1) for l in block[1].split("\n\n",1)[0].splitlines() if "=" in l)
        n=int(f["num_leaves"])
        if n==1:return np.zeros(len(self.A),np.int32),np.zeros(len(self.B),np.int32)
        if int(f["num_cat"]):return native()
        d=np.fromstring(f["decision_type"],sep=" ",dtype=np.int32)
        if not np.isin(d,[0,2,8,10]).all():return native()
        feat=np.fromstring(f["split_feature"],sep=" ",dtype=np.int32)
        thr=np.fromstring(f["threshold"],sep=" ",dtype=np.float64)
        left=np.fromstring(f["left_child"],sep=" ",dtype=np.int32)
        right=np.fromstring(f["right_child"],sep=" ",dtype=np.int32)
        if not(len(feat)==len(thr)==len(left)==len(right)==n-1):raise ValueError("Invalid tree")
        return traverse(self.A,feat,thr,left,right),traverse(self.B,feat,thr,left,right)
