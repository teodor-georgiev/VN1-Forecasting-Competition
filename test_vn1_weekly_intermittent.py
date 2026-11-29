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

def test_cache_exact_prefix_parity():
    y,ids=fixture()
    cache={}
    for cutoff in (78,91,104):
        a,b,o=v.training_examples(y[:,:cutoff],ids)
        x,t,origins=v.training_examples(y[:,:cutoff],ids,cache=cache)
        pd.testing.assert_frame_equal(a,x)
        np.testing.assert_array_equal(b,t)
        assert origins==o
        assert all(origin+13<=cutoff for origin in cache)
    assert len(cache)==4

def test_cached_bias_records_only_complete():
    y=np.arange(2*170,dtype=float).reshape(2,170)
    origins=v.matrix.base.completed_oof_origins(131)
    forecasts={o:np.full((2,13),o,dtype=float) for o in (*origins,131)}
    records=v.completed_bias_records(y,131,forecasts)
    assert [r["origin"] for r in records]==origins
    for r in records:
        o=r["origin"]
        assert o+13<=131
        np.testing.assert_array_equal(r["truth"],y[:,o:o+13])
        np.testing.assert_array_equal(r["champion"],forecasts[o])
