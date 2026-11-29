import json
import numpy as np
import pandas as pd
import pytest
import vn1_ml_forecast_cache as v

def data():
    x=pd.DataFrame({k:[1,2,3] for k in v.KEYS})
    for j in range(13): x[f"week{j}"]=[j,j+1,j+2]
    return x

def test_persistent_hit_does_not_fit(tmp_path):
    d=data();o=10
    identity=v.identity(d,o,{"producer":"test"})
    calls=[]
    def builder():
        calls.append(1)
        return {"incumbent":np.ones((3,13)), "high_lgb25":np.ones((3,13))*2}
    cold=v.ForecastCache(tmp_path,{"producer":"test"},build=True)
    a=cold.get(d,o,builder)
    warm=v.ForecastCache(tmp_path,{"producer":"test"},build=False)
    b=warm.get(d,o,lambda: pytest.fail("warm cache attempted fitting"))
    assert calls==[1] and cold.builds==1 and warm.builds==0 and warm.hits==1
    assert identity==v.identity(d,o,{"producer":"test"})
    for k in a: np.testing.assert_array_equal(a[k],b[k])

def test_future_columns_do_not_change_identity():
    d=data();x=d.copy();x.iloc[:,len(v.KEYS)+10:]=999
    assert v.identity(d,10,{"producer":"x"})==v.identity(x,10,{"producer":"x"})
    x.iloc[0,len(v.KEYS)+9]=999
    assert v.identity(d,10,{"producer":"x"})!=v.identity(x,10,{"producer":"x"})

def test_cache_fails_closed(tmp_path):
    d=data();meta={"producer":"test"}
    cold=v.ForecastCache(tmp_path,meta,build=True)
    cold.get(d,10,lambda:{"incumbent":np.ones((3,13))})
    warm=v.ForecastCache(tmp_path,meta,build=False)
    with pytest.raises(ValueError,match="identity"):
        warm.get(d.iloc[::-1],10)
    with pytest.raises(ValueError,match="identity"):
        v.ForecastCache(tmp_path,{"producer":"changed"},build=False).get(d,10)
    path=tmp_path/"origin-10.npz"
    with path.open("ab") as f: f.write(b"corruption")
    with pytest.raises(ValueError,match="checksum"): warm.get(d,10)
    with pytest.raises(FileNotFoundError): warm.get(d,11)

def test_invalid_predictions_never_published(tmp_path):
    c=v.ForecastCache(tmp_path,{"producer":"test"},build=True)
    with pytest.raises(ValueError):
        c.get(data(),10,lambda:{"incumbent":np.full((3,13),np.nan)})
    assert not list(tmp_path.glob("*.npz"))

def test_prediction_names_and_shapes(tmp_path):
    c=v.ForecastCache(tmp_path,{"producer":"test"},build=True)
    with pytest.raises(ValueError): c.get(data(),10,lambda:{"incumbent":np.ones((3,12))})
    with pytest.raises(ValueError): c.get(data(),10,lambda:{"wrong":np.ones((3,13))})
