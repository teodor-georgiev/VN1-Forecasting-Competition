import numpy as np
import pytest
from vn1_lightgbm_ts import bank,features,fit_experts,anchored,H

def fixture():
    rng=np.random.default_rng(42)
    return rng.poisson(5,size=(48,68)).astype(float),np.column_stack([np.arange(48)%3,np.arange(48)%5,np.arange(48)])

def test_maturity_and_alignment():
    y,ids=fixture()
    A,Y,B,origins=bank(y,ids)
    assert max(origins)+H<=y.shape[1]
    np.testing.assert_array_equal(Y[:len(y)],y[:,origins[0]:origins[0]+H])
    np.testing.assert_array_equal(B,features(y,ids))
    assert len(A)==len(y)*len(origins)
    # A later target change cannot influence features at an earlier origin.
    z=y.copy();z[:,45:]+=100
    np.testing.assert_array_equal(features(y[:,:45],ids),features(z[:,:45],ids))

def test_real_model_reload_and_determinism():
    y,ids=fixture()
    p,m,r=fit_experts(y,ids,rounds=3)
    q,_,s=fit_experts(y,ids,rounds=3)
    for k in ("direct","ts"):
        assert p[k].shape==(len(y),H)
        assert np.isfinite(p[k]).all() and (p[k]>=0).all()
        np.testing.assert_array_equal(p[k],q[k])
    assert len(m["direct"])==13 and len(m["ts"])==2
    assert r["bank_sha256"]==s["bank_sha256"]

def test_anchor_preserves_volume_and_dormant():
    rng=np.random.default_rng(4)
    c=rng.uniform(0,20,(48,H));p=rng.uniform(0,10,c.shape);p[:,3]=0
    active=np.arange(len(c))%2==0
    q=anchored(c,p,active)
    np.testing.assert_array_equal(q[~active],c[~active])
    np.testing.assert_allclose(q.sum(0),c.sum(0),rtol=1e-12)
    np.testing.assert_array_equal(q[:,3],c[:,3])
    with pytest.raises(ValueError):anchored(c,-p,active)


def test_compiled_leaf_exact_forecast_parity():
    y,ids=fixture()
    a,ma,_=fit_experts(y,ids,rounds=5)
    b,mb,_=fit_experts(y,ids,rounds=5,fast_leaf=True)
    for key in ("direct","ts"):
        np.testing.assert_array_equal(a[key],b[key])
    for x,z in zip(ma["ts"],mb["ts"]):
        np.testing.assert_array_equal(x["values"],z["values"])
