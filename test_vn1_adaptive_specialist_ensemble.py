import numpy as np
import pytest
import vn1_adaptive_specialist_ensemble as v

def fixture():
    r=np.repeat(np.arange(5),120)
    c=np.full((len(r),13),10.)
    a=c.copy()
    a[r==0,:4]=20.
    p=c.copy(); p[r==0,:4]=20.
    q=c.copy(); q[r==3]=0.
    return r,{"incumbent":c,"high_lgb50":p,"int_quantile50":q},a

def test_forward_router_learns_only_supported_group():
    r,p,a=fixture()
    records=[dict(origin=118,regime=r,pred=p,truth=a)]
    weights=v.fit_router(records,131)
    assert weights["0:0"]==("high_lgb50",.5)
    assert weights["3:0"]==("incumbent",0.)
    out=v.apply_router(r,p,weights)
    assert np.abs(out-a).sum()<np.abs(p["incumbent"]-a).sum()
    np.testing.assert_array_equal(out[r==4],p["incumbent"][r==4])
    np.testing.assert_array_equal(out[:,4:],p["incumbent"][:,4:])

def test_no_completed_records_and_future_label_guard():
    r,p,a=fixture()
    np.testing.assert_array_equal(v.apply_router(r,p,v.fit_router([],118)),p["incumbent"])
    with pytest.raises(ValueError,match="completed"):
        v.fit_router([dict(origin=118,regime=r,pred=p,truth=a)],130)

def test_fixed_combination_disjoint():
    r,p,a=fixture()
    q=v.combine(r,p,"high_lgb50","int_quantile50")
    np.testing.assert_array_equal(q[r<3],p["high_lgb50"][r<3])
    np.testing.assert_array_equal(q[r==3],p["int_quantile50"][r==3])
    np.testing.assert_array_equal(q[r==4],p["incumbent"][r==4])

def test_two_completed_origins_allow_full_weight():
    r,p,a=fixture()
    records=[dict(origin=o,regime=r,pred=p,truth=a) for o in (118,131)]
    weights=v.fit_router(records,144)
    assert weights["0:0"]==("high_lgb50",1.)
