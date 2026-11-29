import numpy as np
import pandas as pd
import vn1_calendar_event_specialist as v

def test_events_move_with_calendar():
    dates=pd.to_datetime(["2022-11-21","2023-11-20","2023-04-03","2024-03-25","2023-07-03","2023-05-01"])
    f=v.calendar(dates)
    assert list(f["black_friday_week"])==[1,1,0,0,0,0]
    assert list(f["easter_week"])==[0,0,1,1,0,0]
    assert f["us_july4_week"].iloc[4]==1

def test_features_use_only_observed_history():
    dates=pd.date_range("2020-07-06",periods=118,freq="7D")
    y=np.ones((10,118))*5
    ids=pd.DataFrame({"Client":np.arange(10)%2,"Warehouse":np.arange(10)%3,"Product":np.arange(10)})
    c=np.ones((10,13))*4
    a=v.design(y,ids,c,dates)
    assert len(a)==130 and np.isfinite(a.to_numpy()).all()
    assert "black_friday_week" in a
    assert "client_black_friday_lift" in a
