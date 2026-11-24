"""Causal features: kt of all 17 sensors at lags 0, 10, 20, 30, 60 s (looked up by timestamp,
so day boundaries / gaps give NaN), plus solar zenith. Only rows <= t are used."""
import numpy as np, pandas as pd

SENSORS = ['DH1', 'DH2', 'DH3', 'DH4', 'DH5', 'DH6', 'DH7', 'DH8', 'DH9', 'DH10',
           'DH11', 'AP1', 'AP3', 'AP4', 'AP5', 'AP6', 'AP7']
LAGS_S = [0, 10, 20, 30, 60]

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(df.index)
    kt = df[[f'kt_{s}' for s in SENSORS]].set_axis(t)
    feats = {}
    for L in LAGS_S:
        lagged = kt.reindex(t - pd.Timedelta(seconds=L)).to_numpy()
        for i, s in enumerate(SENSORS):
            feats[f'kt_{s}_lag{L}'] = lagged[:, i]
    X = pd.DataFrame(feats, index=df.index)
    for s in SENSORS:                                   # 60-s change of each sensor
        X[f'dkt_{s}_60'] = X[f'kt_{s}_lag0'] - X[f'kt_{s}_lag60']
    X['zenith'] = df['zenith'].to_numpy()
    return X
