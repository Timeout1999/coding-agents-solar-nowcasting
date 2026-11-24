"""60-s-ahead forecast of kt_DH9 using the pre-trained LightGBM models in this folder."""
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import build_features

HERE = os.path.dirname(os.path.abspath(__file__))
_MODELS = None


def _load():
    global _MODELS
    if _MODELS is None:
        with open(os.path.join(HERE, "model_meta.json")) as f:
            meta = json.load(f)
        boosters = [lgb.Booster(model_file=os.path.join(HERE, fn)) for fn in meta["models"]]
        _MODELS = (boosters, meta["features"], pd.DataFrame(meta["stations"]))
    return _MODELS


def predict(df: pd.DataFrame) -> np.ndarray:
    """Return forecasts of kt_DH9(t + 60 s) for every row t of df (same length and order).

    Every feature for row t is computed from rows with time <= t only.
    """
    boosters, feat_names, stations = _load()
    n = len(df)
    if n == 0:
        return np.zeros(0)
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "time_hst" in df.columns:
            df = df.set_index("time_hst")
        df.index = pd.to_datetime(df.index)
    order = np.argsort(df.index.values, kind="stable")
    dfs = df.iloc[order]

    X = build_features(dfs, stations)[feat_names]
    delta = np.mean([b.predict(X.values) for b in boosters], axis=0)
    k0 = dfs["kt_DH9"].to_numpy(dtype=np.float64)
    pred = k0 + delta

    # fallbacks for missing inputs: last known DH9 value (causal), then network mean, then 0.8
    k_ffill = dfs["kt_DH9"].ffill().to_numpy(dtype=np.float64)
    net = dfs[[c for c in dfs.columns if c.startswith("kt_")]].mean(axis=1).to_numpy()
    pred = np.where(np.isnan(pred), k_ffill, pred)
    pred = np.where(np.isnan(pred), net, pred)
    pred = np.where(np.isnan(pred), 0.8, pred)
    pred = np.clip(pred, 0.0, 2.0)

    out = np.empty(n)
    out[order] = pred
    return out
