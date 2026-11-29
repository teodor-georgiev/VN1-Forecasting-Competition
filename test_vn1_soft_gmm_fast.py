import time
import numpy as np
import pytest
import vn1_soft_gmm as reference
import vn1_soft_gmm_fast as fast

def example():
    rng=np.random.default_rng(2026)
    c=rng.uniform(0,40,(1500,13))
    records=[]
    for o in (118,131,144):
        pred={"incumbent":c}
        for i in range(12):
            pred["expert"+str(i)]=np.maximum(c+rng.normal(0,6,c.shape),0.)
        records.append(dict(origin=o,pred=pred,truth=rng.poisson(c).astype(float)))
    p=[rng.dirichlet(np.ones(8),len(c)) for r in records]
    return records,p

def test_cached_errors_match_reference():
    records,p=example()
    cache=fast.ErrorCache()
    cache.add_completed(records[0],131)
    cache.add_completed(records[1],144)
    cache.add_completed(records[2],157)
    for t in (1.,2.):
        q=[reference.temper(x,t) for x in p]
        expected=reference.soft_stats(records,q,8,157)
        actual=cache.soft_stats(records,q,8,157)
        for k in ("ae","se","support","fold_support","total_a","total_s"):
            np.testing.assert_allclose(actual[k],expected[k],rtol=1e-12,atol=1e-7)
        assert actual["opts"]==expected["opts"]
    labels=[x.argmax(1) for x in p]
    a=cache.hard_stats(records,labels,8,157)
    b=reference.hard.error_stats(records,labels,8,157)
    for k in ("ae","se","support","fold_support","total_a","total_s"):
        np.testing.assert_allclose(a[k],b[k],rtol=1e-12,atol=1e-7)
    assert a["opts"]==b["opts"]
    for blocks in (reference.BLOCKS,reference.WEEKLY):
        assert reference.hard.fit_routes(a,blocks,8)==reference.hard.fit_routes(b,blocks,8)
    assert cache.builds==3
    with pytest.raises(ValueError,match="completed"): cache.soft_stats(records,p,8,156)
    with pytest.raises(ValueError,match="completed"): cache.add_completed(records[-1],156)

def test_same_fold_cannot_be_substituted():
    records,p=example()
    cache=fast.ErrorCache()
    cache.add_completed(records[0],131)
    changed=dict(records[0],truth=records[0]["truth"]+1)
    with pytest.raises(ValueError,match="identity"): cache.add_completed(changed,131)

def test_lane_predictions_match_small_real_fit():
    rng=np.random.default_rng(2026)
    y=rng.poisson(5,size=(250,144)).astype(float)
    y[:30]=0
    base=reference.SoftLane();opt=fast.FastLane()
    # Full set of candidate configurations on small data.
    for o in (118,131):
        c=np.full((250,13),5.)
        experts={"incumbent":c,"high_lgb50":c+rng.random(c.shape)}
        a=base.predict(y[:,:o],experts,o);b=opt.predict(y[:,:o],experts,o)
        assert set(a)==set(b)
        for k in a: np.testing.assert_allclose(a[k],b[k],rtol=1e-12,atol=1e-9)
        base.observe(o,y[:,o:o+13]);opt.observe(o,y[:,o:o+13])
