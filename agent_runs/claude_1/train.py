"""Train the 60-s ahead kt_DH9 nowcasting model.

    python train.py          # train final models on all of data/train.csv -> model_*.txt, model_meta.json
    python train.py --cv     # additionally run the 4-fold blocked-by-day cross-validation first
"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import build_features, make_target, TARGET  # noqa: E402

PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    num_leaves=63,
    min_data_in_leaf=500,
    feature_fraction=0.3,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10,
    verbose=-1,
    num_threads=os.cpu_count() or 4,
)
N_ROUNDS = 800
SEEDS = [1, 2, 3]
N_FOLDS = 4


def load():
    df = pd.read_csv(os.path.join(HERE, "data", "train.csv"), index_col="time_hst", parse_dates=True)
    return df.sort_index()


def main():
    t0 = time.time()
    df = load()
    X = build_features(df)
    y_fut, cs_fut = make_target(df)
    k9 = df[f"kt_{TARGET}"].to_numpy(np.float64)
    mask = np.isfinite(y_fut) & np.isfinite(k9)
    # target: change in clear-sky index; weight: clear-sky GHI^2 at t+60 s so that the
    # weighted squared kt error equals the squared GHI error (the evaluation metric)
    y = y_fut - k9
    w = cs_fut ** 2 / 1e6
    print(f"features {X.shape} built in {time.time() - t0:.0f}s", flush=True)

    if "--cv" in sys.argv:
        dates = df.index.normalize()
        folds = np.array_split(np.sort(dates.unique()), N_FOLDS)
        se_m, se_p = [], []
        for fd in folds:
            te = dates.isin(fd) & mask
            tr = ~dates.isin(fd) & mask
            b = lgb.train(dict(PARAMS, seed=SEEDS[0]), lgb.Dataset(X[tr], y[tr], weight=w[tr]), N_ROUNDS)
            p = b.predict(X[te]) + k9[te]
            e = ((np.clip(p, 0, 2) - y_fut[te]) * cs_fut[te]) ** 2
            ep = ((k9[te] - y_fut[te]) * cs_fut[te]) ** 2
            se_m.append(e); se_p.append(ep)
            print(f"fold {str(fd[0])[:10]}..{str(fd[-1])[:10]}: RMSE model {np.sqrt(e.mean()):.2f} "
                  f"persistence {np.sqrt(ep.mean()):.2f} skill {1 - np.sqrt(e.mean() / ep.mean()):.4f}",
                  flush=True)
        r, rp = np.sqrt(np.concatenate(se_m).mean()), np.sqrt(np.concatenate(se_p).mean())
        print(f"CV overall: RMSE model {r:.2f} persistence {rp:.2f} skill {1 - r / rp:.4f}", flush=True)

    ds = lgb.Dataset(X[mask], y[mask], weight=w[mask])
    files = []
    for s in SEEDS:
        b = lgb.train(dict(PARAMS, seed=s), ds, N_ROUNDS)
        fn = f"model_seed{s}.txt"
        b.save_model(os.path.join(HERE, fn))
        files.append(fn)
        print(f"saved {fn} ({time.time() - t0:.0f}s)", flush=True)
    meta = dict(features=list(X.columns), model_files=files, params=PARAMS, n_rounds=N_ROUNDS,
                target="kt_DH9(t+60s) - kt_DH9(t)")
    with open(os.path.join(HERE, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
