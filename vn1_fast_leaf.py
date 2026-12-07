"""Fast numerical finite-feature LightGBM one-tree leaf traversal; safe native fallback."""
import numpy as np
from numba import njit
@njit(cache=True)
def traverse(x,feature,threshold,left,right):
    out=np.empty(x.shape[0],dtype=np.int32)
    for i in range(x.shape[0]):
        node=0
        while node>=0:
            if x[i,feature[node]]<=threshold[node]:
                node=left[node]
            else:
                node=right[node]
        out[i]=-node-1
    return out

def leaf_indices(model_string,x,booster):
    if booster.num_trees()!=1: raise ValueError("Single-tree booster required")
    # Only ordinary single numerical trees, finite data, no zero-as-missing.
    block=model_string.split("Tree=0\n",1)
    if len(block)!=2:return booster.predict(x,pred_leaf=True,num_threads=1).reshape(-1).astype(int)
    body=block[1].split("\n\n",1)[0]
    fields=dict(line.split("=",1) for line in body.splitlines() if "=" in line)
    n=int(fields["num_leaves"])
    if n==1:return np.zeros(len(x),dtype=np.int32)
    if int(fields["num_cat"]) or not np.isfinite(x).all():
        return booster.predict(x,pred_leaf=True,num_threads=1).reshape(-1).astype(int)
    decision=np.fromstring(fields["decision_type"],sep=" ",dtype=np.int32)
    if not np.isin(decision,[0,2,8,10]).all():
        return booster.predict(x,pred_leaf=True,num_threads=1).reshape(-1).astype(int)
    f=np.fromstring(fields["split_feature"],sep=" ",dtype=np.int32)
    t=np.fromstring(fields["threshold"],sep=" ",dtype=np.float64)
    l=np.fromstring(fields["left_child"],sep=" ",dtype=np.int32)
    r=np.fromstring(fields["right_child"],sep=" ",dtype=np.int32)
    if not(len(f)==len(t)==len(l)==len(r)==n-1):
        raise ValueError("Invalid tree")
    return traverse(np.ascontiguousarray(x),f,t,l,r)
