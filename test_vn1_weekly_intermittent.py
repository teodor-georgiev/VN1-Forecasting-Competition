import numpy as np
import pandas as pd
import vn1_weekly_intermittent as v

def fixture():
    y=np.zeros((80,104))
    y[:60,::4]=np.arange(1,61)[:,None]%7+1
    y[60:70]=5
    ids=pd.DataFrame({"Client":np.arange(80)%4,"Warehouse":np.arange(80)%3,"Product":np.arange(80)})
    return y,ids

def test_completed_targets_and_causality():
    y,ids=fixture()
    X,t,origins=v.training_examples(y,ids)
    assert max(origins)+13<=y.shape[1]
    assert len(X)==len(t)>0
    assert np.isfinite(X.to_numpy()).all()
    z=y.copy()
    z[:,90:]=100
    m=v.eligible(y[:,:78])
    pd.testing.assert_frame_equal(v.features(y[:,:78],ids,m),v.features(z[:,:78],ids,m))

def test_real_model_and_pool_conservation():
    y,ids=fixture()
    control=np.full((80,13),2.)
    results,meta=v.forecasts(y,ids,control)
    assert set(results)==set(v.POLICIES)
    assert meta["samples"]>0
    m=v.eligible(y)
    for k,q in results.items():
        assert np.isfinite(q).all() and (q>=0).all()
        np.testing.assert_array_equal(q[~m],control[~m])
        if k!="weekly_free25":
            np.testing.assert_allclose(q.sum(axis=0),control.sum(axis=0))

def test_no_eligible_fallback():
    y,ids=fixture()
    y[:]=0
    c=np.ones((80,13))
    results,_=v.forecasts(y,ids,c)
    for p in results.values(): np.testing.assert_array_equal(p,c)
