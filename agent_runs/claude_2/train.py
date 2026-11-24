"""Train the 60-s-ahead kt_DH9 nowcasting model.

Usage:  python train.py          (run from this folder)
Writes: model_seed*.txt (LightGBM boosters) and model_meta.json, which predict.py loads.
Uses only data/train.csv (stations.csv coordinates are embedded in predict.py).
"""
import os
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

from predict import build_features, TARGET, H, KT_CLIP

HERE = os.path.dirname(os.path.abspath(__file__))

PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=0.5,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10.0,
    verbose=-1,
    num_threads=os.cpu_count() or 4,
)
N_ROUNDS = 900          # ~1.1 x mean best iteration of the blocked 4-fold CV
SEEDS = [1, 2, 3]
WEIGHT_MODE = "none"    # sample weighting chosen by CV (none 124.27 < cs1 124.51 < cs2 124.77 W/m2)


def make_target(df):
    """y = kt_DH9(t+60s) - kt_DH9(t); weight helpers. NaN where t+60 s is not in df."""
    g = df.copy()
    g.index = pd.to_datetime(g.index)
    g = g.asfreq("10s")
    kt = g[f"kt_{TARGET}"].clip(*KT_CLIP)
    y = (kt.shift(-H) - kt).reindex(pd.to_datetime(df.index))
    cs_f = g["ghi_cs"].shift(-H).reindex(pd.to_datetime(df.index))
    return y.values, cs_f.values


def sample_weight(cs_f, mode):
    if mode == "cs2":
        return (cs_f / 1000.0) ** 2
    if mode == "cs1":
        return cs_f / 1000.0
    return np.ones_like(cs_f)


def main():
    t0 = time.time()
    df = pd.read_csv(os.path.join(HERE, "data", "train.csv"), index_col="time_hst", parse_dates=True)
    X = build_features(df)
    y, cs_f = make_target(df)
    ok = np.isfinite(y)
    w = sample_weight(cs_f, WEIGHT_MODE)
    print(f"features {X.shape}, training rows {ok.sum()}, {time.time() - t0:.0f}s")

    files = []
    for seed in SEEDS:
        p = dict(PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
        ds = lgb.Dataset(X.values[ok], y[ok], weight=w[ok], feature_name=list(X.columns))
        b = lgb.train(p, ds, N_ROUNDS)
        fn = f"model_seed{seed}.txt"
        b.save_model(os.path.join(HERE, fn))
        files.append(fn)
        print(f"seed {seed} done, {time.time() - t0:.0f}s")

    meta = dict(features=list(X.columns), model_files=files, params=PARAMS,
                n_rounds=N_ROUNDS, weight_mode=WEIGHT_MODE, target="kt_DH9(t+60s) - kt_DH9(t)")
    with open(os.path.join(HERE, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    # in-sample sanity check
    pred = np.clip(X.pipe(lambda d: np.mean([lgb.Booster(model_file=os.path.join(HERE, fn)).predict(d.values)
                                              for fn in files], axis=0)), -2, 2)
    e = (pred[ok] - y[ok]) * cs_f[ok]
    e0 = y[ok] * cs_f[ok]
    print(f"in-sample RMSE {np.sqrt(np.mean(e ** 2)):.2f} vs smart persistence "
          f"{np.sqrt(np.mean(e0 ** 2)):.2f} W/m2; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
