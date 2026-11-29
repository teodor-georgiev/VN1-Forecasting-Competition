import numpy as np
import pytest
import vn1_cluster_adaptive as v

def test_features_are_finite_and_causal():
    rng=np.random.default_rng(42)
    y=rng.poisson(5,size=(300,131)).astype(float)
    y[:30]=0
    z=y.copy();z[:,118:]=999
    a,m=v.features(y[:,:118]);b,n=v.features(z[:,:118])
    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(m,n)
    assert np.isfinite(a).all() and not m[:30].any()

@pytest.mark.parametrize("algorithm",["kmeans","gmm"])
def test_clusters_share_frozen_mapping_and_keep_dormant(algorithm):
    rng=np.random.default_rng(1)
    y=np.vstack([rng.poisson(3,(120,118)),rng.poisson(50,(120,118)),np.zeros((20,118))])
    x,m=v.features(y)
    labels,now=v.assign_clusters([(x,m)],(x,m),algorithm,4)
    np.testing.assert_array_equal(labels[0],now)
    assert (now[-20:]==-1).all()
    assert len(np.unique(now[m]))>=2

def test_router_uses_completed_windows_and_keeps_dormant():
    g=np.repeat(np.arange(2),220);g=np.r_[g,np.full(20,-1)]
    c=np.full((len(g),13),10.)
    p=c.copy();p[g==0,0]=20.;p[g==0,1]=0.
    a=c.copy();a[g==0,0]=20.
    rec=[dict(origin=o,pred={"incumbent":c,"high_lgb50":p},truth=a) for o in (118,131)]
    stats=v.error_stats(rec,[g,g],2,144)
    w=v.fit_routes(stats,v.WEEKLY,2)
    result=v.apply(g,rec[0]["pred"],w,v.WEEKLY)
    np.testing.assert_array_equal(result,a)
    with pytest.raises(ValueError,match="completed"): v.error_stats(rec,[g,g],2,143)

def test_no_history_fallback():
    y=np.ones((250,118))*5
    p={"incumbent":np.full((250,13),5.)}
    model=v.ClusterLane()
    q=model.predict(y,p,118)
    assert set(q)==set(v.CANDIDATES)
    for a in q.values(): np.testing.assert_array_equal(a,p["incumbent"])
