import numpy as np
import vn1_foundation_group_router as v

def test_selection_and_group_anchoring():
    y=np.zeros((600,105))
    y[:120]=5
    y[120:240]=np.tile([1,100,2],35)
    y[240:360,-13:]=50
    y[360:480,::4]=9
    c=np.full((600,13),2.)
    r=v.adaptive.matrix._regimes(y)
    calls=[]
    def infer(x):
        calls.append(x.copy())
        return np.full((len(x),13),4.)
    pred,chosen,counts=v.foundation_candidates(y,c,infer,limit=8,batch=4)
    assert len(chosen)>0 and max(counts)<=8
    assert sum(len(x) for x in calls)==len(chosen)
    for p in pred.values():
        np.testing.assert_array_equal(p[~np.isin(np.arange(len(y)),chosen)],c[~np.isin(np.arange(len(y)),chosen)])
        np.testing.assert_array_equal(p[r==4],c[r==4])
    for g in range(4):
        m=(r==g)&np.isin(np.arange(len(y)),chosen)
        np.testing.assert_allclose(pred["anchored50"][m].sum(axis=0),c[m].sum(axis=0))
    assert np.any(pred["raw25"]!=c)
