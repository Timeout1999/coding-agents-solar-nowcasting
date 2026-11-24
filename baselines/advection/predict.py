"""Cloud-advection persistence reference: predict(df) -> kt_DH9(t+60) for every row, in input order."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from advection_core import forecast, station_xy

_CFG = json.load(open(HERE / 'config.json'))
_XY = station_xy(HERE.parents[1] / 'agent_task/data/stations.csv')


def predict(df: pd.DataFrame) -> np.ndarray:
    t = pd.to_datetime(df.index)
    order = np.argsort(t.to_numpy().astype('datetime64[s]').astype(np.int64), kind='stable')
    d = df.iloc[order].copy(); d.index = t[order]
    out = np.empty(len(df))
    out[order] = forecast(d, _XY, _CFG['W'], _CFG['sigma'])
    return out
