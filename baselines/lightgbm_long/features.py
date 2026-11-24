"""Causal features: kt of all 17 sensors at lags 0, 10, ..., 300 s (looked up by timestamp, so day
boundaries / gaps give NaN), their 60-s changes, and solar zenith (545 features). Only rows <= t are used."""
import numpy as np, pandas as pd

SENSORS = ['DH1', 'DH2', 'DH3', 'DH4', 'DH5', 'DH6', 'DH7', 'DH8', 'DH9', 'DH10',
           'DH11', 'AP1', 'AP3', 'AP4', 'AP5', 'AP6', 'AP7']
LAGS_S = list(range(0, 301, 10))


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(df.index)
    kt = df[[f'kt_{s}' for s in SENSORS]].set_axis(t)
    feats = {}
    for L in LAGS_S:
        lagged = kt.reindex(t - pd.Timedelta(seconds=L)).to_numpy()
        for i, s in enumerate(SENSORS):
            feats[f'kt_{s}_lag{L}'] = lagged[:, i]
    X = pd.DataFrame(feats, index=df.index)
    for s in SENSORS:
        X[f'dkt_{s}_60'] = X[f'kt_{s}_lag0'] - X[f'kt_{s}_lag60']
    X['zenith'] = df['zenith'].to_numpy()
    return X
