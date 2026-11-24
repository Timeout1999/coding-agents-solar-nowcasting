"""Causal features for the lasso reference: kt of all 17 sensors at lags 0, 10, ..., 300 s (527).
A missing lag is replaced by the same sensor's lag-0 value, then by kt_DH9 at lag 0 (deterministic, causal)."""
import numpy as np, pandas as pd

SENSORS = ['DH1', 'DH2', 'DH3', 'DH4', 'DH5', 'DH6', 'DH7', 'DH8', 'DH9', 'DH10',
           'DH11', 'AP1', 'AP3', 'AP4', 'AP5', 'AP6', 'AP7']
LAGS_S = list(range(0, 301, 10))


def make_features(df: pd.DataFrame) -> np.ndarray:
    t = pd.to_datetime(df.index)
    kt = df[[f'kt_{s}' for s in SENSORS]].set_axis(t)
    lag0 = kt.to_numpy()
    dh9 = df['kt_DH9'].to_numpy()
    lag0 = np.where(np.isnan(lag0), dh9[:, None], lag0)
    cols = []
    for L in LAGS_S:
        lagged = kt.reindex(t - pd.Timedelta(seconds=L)).to_numpy()
        cols.append(np.where(np.isnan(lagged), lag0, lagged))
    return np.hstack(cols)


NAMES = [f'kt_{s}_lag{L}' for L in LAGS_S for s in SENSORS]
