"""60-s ahead forecast of kt_DH9.

Usage:
    from predict import predict
    yhat = predict(df)   # df formatted like data/train.csv (index column time_hst)
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from features import SENSORS, TARGET, build_features  # noqa: E402

_MODELS = None
_META = None


def _load():
    global _MODELS, _META
    if _MODELS is None:
        with open(os.path.join(HERE, "model_meta.json")) as f:
            _META = json.load(f)
        _MODELS = [lgb.Booster(model_file=os.path.join(HERE, fn)) for fn in _META["model_files"]]
    return _MODELS, _META


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "time_hst" in df.columns:
        df = df.set_index("time_hst")
    df.index = pd.to_datetime(df.index)
    df.index.name = "time_hst"
    for s in SENSORS:
        c = f"kt_{s}"
        if c not in df.columns and f"ghi_{s}" in df.columns:
            df[c] = df[f"ghi_{s}"] / df["ghi_cs"]
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def predict(df: pd.DataFrame) -> np.ndarray:
    models, meta = _load()
    d = _prepare(df)
    n = len(d)
    if n == 0:
        return np.zeros(0)
    # sort chronologically (stable) for feature computation, then restore order
    order = np.argsort(d.index.values, kind="stable")
    ds = d.iloc[order]
    X = build_features(ds)[meta["features"]]
    delta = np.mean([m.predict(X) for m in models], axis=0)
    k9 = ds[f"kt_{TARGET}"].to_numpy(np.float64)
    pred = k9 + delta
    # fallbacks if the DH9 value is missing at time t
    if not np.all(np.isfinite(pred)):
        last = pd.Series(k9).ffill().to_numpy()
        net = ds[[f"kt_{s}" for s in SENSORS]].mean(axis=1).to_numpy()
        pred = np.where(np.isfinite(pred), pred, last)
        pred = np.where(np.isfinite(pred), pred, net)
        pred = np.where(np.isfinite(pred), pred, 1.0)
    pred = np.clip(pred, 0.0, 2.0)
    out = np.empty(n)
    out[order] = pred
    return out
