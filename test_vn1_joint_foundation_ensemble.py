import numpy as np
import pandas as pd
import pytest
import vn1_joint_foundation_ensemble as v

def test_weekly_routes_are_forward_only():
    r=np.repeat(np.arange(5),220)
    c=np.ones((len(r),13))*10
    p=c.copy();p[r==0,0]=20;p[r==0,1]=0
    a=c.copy();a[r==0,0]=20
    rec=[dict(origin=o,regime=r,pred={"incumbent":c,"high_joint":p},truth=a) for o in (118,131)]
    weights=v.fit(rec,144,v.WEEKLY)
    assert weights["0:0"]==("high_joint",1.)
    assert weights["0:1"]==("incumbent",0.)
    out=v.apply(r,rec[0]["pred"],weights,v.WEEKLY)
    np.testing.assert_array_equal(out,a)
    with pytest.raises(ValueError,match="completed"): v.fit(rec,143,v.WEEKLY)
    assert all(w==0 for n,w in v.fit(rec[:1],131,v.WEEKLY).values())

def test_anchored_joint_keeps_unselected_and_dormant_unchanged():
    r=np.repeat(np.arange(5),3);c=np.ones((15,13))*10
    ix=np.array([0,1,3,4,6,7,9,10])
    a=np.repeat(np.arange(1,9)[:,None],13,axis=1).astype(float)
    out=v.foundation_experts(r,c,ix,a,a[::-1])
    for name,p in out.items():
        np.testing.assert_array_equal(p[np.setdiff1d(np.arange(15),ix)],c[np.setdiff1d(np.arange(15),ix)])
        assert np.isfinite(p).all() and (p>=0).all()
        if "anchored" in name:
            for g in range(4): np.testing.assert_allclose(p[r==g].sum(axis=0),c[r==g].sum(axis=0))

def test_cache_exact_origin_identity(tmp_path):
    ids=pd.DataFrame({"Client":[0,1],"Warehouse":[1,1],"Product":[5,7]})
    y=np.ones((2,118));ix=np.array([0,1]);p=np.ones((2,13))
    path=tmp_path/"test.npz"
    v.write_cache(path,ids,y,118,ix,p,"chronos2-small")
    np.testing.assert_array_equal(v.read_cache(path,ids,y,118,ix,"chronos2-small"),p)
    with pytest.raises(ValueError): v.read_cache(path,ids,y+1,118,ix,"chronos2-small")
    with pytest.raises(ValueError): v.read_cache(path,ids.iloc[::-1],y,118,ix,"chronos2-small")
