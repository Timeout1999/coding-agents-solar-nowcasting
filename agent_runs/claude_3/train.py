"""Train the 60-s-ahead DH9 clear-sky-index nowcaster.

Usage:  python train.py        (from this folder)
Writes: model_seed0.txt, model_seed1.txt, model_seed2.txt, model_meta.json
"""
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import build_features, make_target

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [0, 1, 2]
NUM_ROUNDS = 800  # chosen from time-split validation (best iteration 440-780 on shorter training sets)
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


def main():
    t0 = time.time()
    df = pd.read_csv(os.path.join(HERE, "data", "train.csv"), index_col="time_hst", parse_dates=True)
    stations = pd.read_csv(os.path.join(HERE, "data", "stations.csv"))
    df = df.sort_index()
    X = build_features(df, stations)
    y, cs_future = make_target(df)  # target: kt(t+60) - kt(t)
    ok = ~np.isnan(y)
    # weight by clear-sky GHI^2 at t+60 so that the L2 loss on kt equals the GHI MSE
    w = cs_future ** 2
    w = w / np.nanmean(w[ok])
    print(f"features {X.shape} built in {time.time() - t0:.0f}s; {ok.sum()} training rows")

    dtrain = lgb.Dataset(X.values[ok], y[ok], weight=w[ok], feature_name=list(X.columns),
                         free_raw_data=False)
    files = []
    for seed in SEEDS:
        p = dict(PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
        m = lgb.train(p, dtrain, NUM_ROUNDS)
        fn = f"model_seed{seed}.txt"
        m.save_model(os.path.join(HERE, fn))
        files.append(fn)
        print(f"saved {fn} ({time.time() - t0:.0f}s)")

    with open(os.path.join(HERE, "model_meta.json"), "w") as f:
        json.dump({"models": files, "features": list(X.columns), "target": "kt_DH9(t+60s) - kt_DH9(t)",
                   "stations": stations.to_dict(orient="list")},
                  f, indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
