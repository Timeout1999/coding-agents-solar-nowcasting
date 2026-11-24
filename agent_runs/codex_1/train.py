"""Fit the DH9 model. Optionally run the chronological holdout with --validate."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import cholesky, solve
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from predict import (N_FILTER, ROOT, SENSORS, TARGET, Nowcast, day_features, geometry,
                     index_values, segments, station_history, timestamps)


def fit_filters(df, times):
    """Pool similar half-hour propagation patterns into fixed linear filters."""
    grams, right_sides = [], []
    for start, end in segments(times):
        kt = index_values(df.iloc[start:end])
        X, centre = station_history(kt)
        y = kt[6:, TARGET] - centre[:-6, 0]
        for i in range(0, len(y)-89, 180):
            chunk = X[i:min(i+180, len(y))].astype("float64")
            grams.append(chunk.T @ chunk)
            right_sides.append(chunk.T @ y[i:i+len(chunk)])
    prior = np.zeros(grams[0].shape[0])
    for sensor in ("DH5", "AP1", "AP3", "DH2"):
        prior[SENSORS.index(sensor)] = .25
    ridge = np.eye(len(prior))
    # Cluster by similarity of predictions under the training input covariance.
    coefficients = [solve(G+ridge, b+prior, assume_a="pos") for G, b in zip(grams, right_sides)]
    metric = cholesky(np.mean(grams, axis=0)+.05*ridge, lower=True)
    groups = KMeans(n_clusters=N_FILTER, n_init=5, random_state=57).fit_predict(coefficients @ metric)
    bank = []
    for group in range(N_FILTER):
        which = np.flatnonzero(groups == group)
        G = sum(grams[j] for j in which)
        b = sum(right_sides[j] for j in which)
        penalty = 1. + .05*len(which)
        bank.append(solve(G+penalty*ridge, b+penalty*prior, assume_a="pos"))
    return np.ascontiguousarray(np.column_stack(bank), dtype="float32")


def prepare(folder, validate):
    cols = pd.read_csv(ROOT / "data/train.csv", nrows=0).columns
    cols = [s for s in cols if s.startswith("kt_") or s in ("ghi_cs", "ghi_DH9", "time_hst")]
    df = pd.read_csv(ROOT / "data/train.csv", usecols=cols, index_col="time_hst",
                     dtype={s: "float32" for s in cols if s != "time_hst"})
    times = timestamps(df)
    maps = geometry()
    held_out = (times >= "2010-08-20") if validate else np.zeros(len(times), dtype=bool)
    bank = fit_filters(df.loc[~held_out], times[~held_out])
    dataset = None
    targets = np.full((len(df), 4), np.nan, dtype="float32")
    for start, end in segments(times):
        block = df.iloc[start:end]
        features, past, weather = day_features(block, times[start:end], maps, bank)
        if dataset is None:
            dataset = np.memmap(Path(folder) / "features", mode="w+", dtype="float16",
                                shape=(len(df), features.shape[1]))
        dataset[start:end] = features
        if end-start > 6:
            targets[start:end-6] = np.column_stack([block.kt_DH9.iloc[6:], block.ghi_cs.iloc[6:],
                                                    block.ghi_DH9.iloc[6:], block.kt_DH9.iloc[:-6]])
    valid = np.isfinite(targets).all(axis=1)
    return (dataset, targets, np.flatnonzero(valid & ~held_out), np.flatnonzero(valid & held_out),
            (past, weather), maps, bank)


def forecast(model, dataset, indices):
    model.eval()
    pred = []
    with torch.inference_mode():
        for rows in np.array_split(indices, max(1, (len(indices)+511)//512)):
            pred.append(model(torch.from_numpy(dataset[rows]).float()).clamp(0, 2).numpy())
    return np.concatenate(pred)


def rmse(kt, truths):
    return np.sqrt(np.mean((kt*truths[:, 1] - truths[:, 2])**2, dtype="float64"))


def fit(seed, dataset, targets, train_rows, val_rows, widths):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Nowcast(*widths)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.006)
    epochs = 16
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00008)
    average = None
    count = 0
    for epoch in range(epochs):
        model.train()
        # Adjacent 10-second examples overlap heavily. Vary the sampled phase each epoch.
        rows = rng.permutation(train_rows[epoch % 2::2])
        for i in range(0, len(rows), 512):
            ix = rows[i:i+512]
            feat = torch.from_numpy(dataset[ix]).float()
            label = torch.from_numpy(targets[ix, 0])
            sun = torch.from_numpy(targets[ix, 1]) / 850.
            loss = ((model(feat) - label).square() * (.08 + sun.square())).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        schedule.step()
        if epoch >= 5:
            count += 1
            if average is None:
                average = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    average[k].lerp_(v, 1./count)
        if (epoch+1) % 4 == 0:
            msg = f"seed {seed} epoch {epoch+1}/{epochs}"
            if len(val_rows):
                msg += f"  validation RMSE {rmse(forecast(model, dataset, val_rows), targets[val_rows]):.3f}"
            print(msg, flush=True)
    model.load_state_dict(average)
    return average, (forecast(model, dataset, val_rows) if len(val_rows) else None)


def run(validate, folder):
    with threadpool_limits(limits=2):
        dataset, targets, train_rows, val_rows, widths, maps, bank = prepare(folder, validate)
    print(f"Training on {len(train_rows)} origins, validating on {len(val_rows)}", flush=True)
    weights, predictions = [], []
    for seed in (31, 79):
        state, predicted = fit(seed, dataset, targets, train_rows, val_rows, widths)
        weights.append(state)
        predictions.append(predicted)
    if validate:
        holdout = targets[val_rows]
        est = rmse(np.mean(predictions, axis=0), holdout)
        persist = rmse(holdout[:, 3], holdout)
        print(f"Holdout: model {est:.5f}, persistence {persist:.5f}, skill {1-est/persist:.3%}",
              flush=True)
    else:
        temp = ROOT / "nowcast.pt.tmp"
        torch.save(dict(widths=widths, maps=torch.from_numpy(maps), bank=torch.from_numpy(bank),
                        models=weights), temp)
        temp.replace(ROOT / "nowcast.pt")
    del dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="score the August 20-31 holdout")
    args = parser.parse_args()
    torch.set_num_threads(3)
    with tempfile.TemporaryDirectory() as folder:
        run(args.validate, folder)
