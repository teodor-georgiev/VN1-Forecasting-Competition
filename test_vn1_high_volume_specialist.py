import numpy as np
import pandas as pd
import vn1_high_volume_specialist as v

def fixture():
    rng=np.random.default_rng(42)
    y=rng.poisson(np.linspace(3,50,100)[:,None],size=(100,131)).astype(float)
    y[-10:]=0
    ids=pd.DataFrame({"Client":np.arange(100)%5,"Warehouse":np.arange(100)%3,"Product":np.arange(100)})
    return y,ids

def test_mask_and_feature_cutoff():
    y,ids=fixture()
    m=v.eligible(y[:,:105])
    assert m.sum()>=50 and not m[-10:].any()
    p=np.full((100,13),5.)
    x=v.design(y[:,:105],ids,p,m)
    z=y.copy(); z[:,105:]=10000
    pd.testing.assert_frame_equal(x,v.design(z[:,:105],ids,p,m))
    assert len(x)==13*m.sum() and np.isfinite(x.to_numpy()).all()

def test_model_fit_and_conservation():
    y,ids=fixture()
    p=np.repeat(y[:,:105][:,-13:].mean(axis=1)[:,None],13,axis=1)
    records=[v.record(y[:,:118],ids,105,p)]
    c=np.repeat(y[:,:118][:,-13:].mean(axis=1)[:,None],13,axis=1)
    out,meta=v.forecasts(y[:,:118],ids,c,records,iterations=10)
    m=v.eligible(y[:,:118])
    assert set(out)==set(v.POLICIES) and meta["training_rows"]>0
    for k,q in out.items():
        assert (q>=0).all() and np.isfinite(q).all()
        np.testing.assert_array_equal(q[~m],c[~m])
        if not k.endswith("free"): np.testing.assert_allclose(q.sum(axis=0),c.sum(axis=0))
    assert any(not np.array_equal(q,c) for k,q in out.items() if k!="incumbent")

def test_incomplete_oof_rejected():
    import pytest
    y,ids=fixture()
    p=np.ones((100,13))
    with pytest.raises(ValueError,match="completed"):
        v.record(y[:,:110],ids,105,p)
