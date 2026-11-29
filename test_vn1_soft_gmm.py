import numpy as np
import pytest
import vn1_soft_gmm as v

def test_temperature_and_dormant():
    p=np.array([[.9,.1],[.5,.5],[0.,0.]])
    np.testing.assert_array_equal(v.temper(p,1.),p)
    q=v.temper(p,2.)
    assert .5<q[0,0]<.9
    np.testing.assert_allclose(q.sum(1),[1,1,0])
    assert np.all(q>=0)

def test_convex_soft_route_and_hard_parity():
    c=np.full((3,13),10.)
    a=np.full((3,13),20.)
    b=np.full((3,13),4.)
    pred={"incumbent":c,"a":a,"b":b}
    w={"0:0":("a",1.),"1:0":("b",.5)}
    p=np.array([[.75,.25],[0.,1.],[0.,0.]])
    out=v.apply_soft(p,pred,w,v.BLOCKS)
    np.testing.assert_allclose(out[:,0],[16.75,7,10])
    np.testing.assert_array_equal(out[:,4:],c[:,4:])
    hard=np.array([[1.,0.],[0.,1.],[0.,0.]])
    np.testing.assert_allclose(v.apply_soft(hard,pred,w,v.BLOCKS),v.hard.apply(np.array([0,1,-1]),pred,w,v.BLOCKS))

def test_weighted_stats_equal_hard_stats():
    g=np.r_[np.zeros(120,dtype=int),np.ones(120,dtype=int),-1]
    c=np.full((len(g),13),10.)
    a=c.copy();a[g==0,:4]=20.
    p=np.zeros((len(g),2));m=g>=0;p[np.where(m)[0],g[m]]=1.
    records=[dict(origin=118,pred={"incumbent":c,"a":a},truth=a)]
    x=v.soft_stats(records,[p],2,131)
    y=v.hard.error_stats(records,[g],2,131)
    for k in ("ae","se","support","fold_support","total_a","total_s"):
        np.testing.assert_allclose(x[k],y[k])
    assert x["opts"]==y["opts"]
    with pytest.raises(ValueError,match="completed"): v.soft_stats(records,[p],2,130)

def test_gmm_frozen_mapping():
    rng=np.random.default_rng(42)
    y=np.vstack([rng.poisson(3,(100,118)),rng.poisson(25,(100,118)),np.zeros((20,118))])
    f=v.hard.features(y)
    old,new=v.assign_probabilities([f],f,4)
    np.testing.assert_allclose(old[0],new)
    np.testing.assert_allclose(new.sum(1),np.r_[np.ones(200),np.zeros(20)])

def test_no_history_fallback():
    lane=v.SoftLane()
    y=np.full((240,118),5.)
    c=np.full((240,13),5.)
    out=lane.predict(y,{"incumbent":c},118)
    assert set(out)==set(lane.candidates)
    for p in out.values(): np.testing.assert_array_equal(p,c)

def test_gate_rejects_fold_inconsistency():
    result={"training_scores":{"base":.52,"soft":.51},"holdout_scores":{"base":.47,"soft":.46},
            "fold_scores":{"118":{"base":.5,"soft":.5},"131":{"base":.5,"soft":.51},"144":{"base":.5,"soft":.49},"157":{"base":.47,"soft":.46}}}
    v.apply_gate(result,("soft",))
    assert not result["accepted"] and result["soft_fold_wins"]["soft"]==1

def test_gate_accepts_cv_selected_consistent_winner():
    result={"training_scores":{"base":.52,"soft":.51},"holdout_scores":{"base":.47,"soft":.46},
            "fold_scores":{"118":{"base":.5,"soft":.5},"131":{"base":.5,"soft":.49},"144":{"base":.5,"soft":.49},"157":{"base":.47,"soft":.46}}}
    v.apply_gate(result,("soft",))
    assert result["accepted"] and result["selected"]=="soft"

def test_gate_rejects_missing_holdout_manifest():
    result={"training_scores":{"base":.52,"soft":.51},"holdout_scores":{"base":.47,"soft":.46},
            "fold_scores":{"118":{"base":.5,"soft":.5},"131":{"base":.5,"soft":.49},"144":{"base":.5,"soft":.49}}}
    with pytest.raises(ValueError,match="manifest"): v.apply_gate(result,("soft",))
