"""Run with --validate for the chronological holdout or without flags to refit."""

import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from predict import MODEL_TYPES, ROOT, SENSORS, features, segments, timestamps


def load_data():
    cols = ["time_hst", "ghi_cs", "ghi_DH9", *["kt_" + s for s in SENSORS]]
    df = pd.read_csv(ROOT / "data" / "train.csv", usecols=cols,
                     dtype={c: "float32" for c in cols if c != "time_hst"}, index_col="time_hst")
    times = timestamps(df)
    x = None
    labels = np.full((len(df), 3), np.nan, np.float32)
    baseline = np.empty(len(df), np.float32)
    with threadpool_limits(limits=1, user_api="blas"):
        for a, b in segments(times):
            values = features(df.iloc[a:b], times[a:b])
            if x is None:
                x = np.empty((len(df), values.shape[1]), np.float16)
            x[a:b] = values
            baseline[a:b] = df["kt_DH9"].iloc[a:b]
            if b - a > 6:
                labels[a:b - 6] = df.iloc[a + 6:b][["kt_DH9", "ghi_cs", "ghi_DH9"]].to_numpy()
    return times, torch.from_numpy(x), torch.from_numpy(labels), torch.from_numpy(baseline)


def fitted_model(x, y, train_rows, validation, name, seed, epochs):
    torch.manual_seed(seed)
    model = MODEL_TYPES[name](x.shape[1])
    if name == "station":
        stations = pd.read_csv(ROOT / "data" / "stations.csv").set_index("station").loc[SENSORS]
        origin = stations.loc["DH9"]
        east = (stations.lon - origin.lon) * np.cos(np.deg2rad(origin.lat))
        north = stations.lat - origin.lat
        # Local east/north displacement in units of 500 metres.
        model.offsets.copy_(torch.as_tensor(np.column_stack([east, north]) * (111_195 / 500)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.004)
    # Averaging recent weights reduces minibatch noise in the deployed model.
    averaged = MODEL_TYPES[name](x.shape[1]).eval()
    averaged.load_state_dict(model.state_dict())
    for epoch in range(epochs):
        phase = epoch / max(1, epochs - 1)
        rate = 0.00013 + 0.00135 * (1 + math.cos(math.pi * phase)) / 2
        for group in optimizer.param_groups:
            group["lr"] = rate
        model.train()
        order = train_rows[torch.randperm(len(train_rows))]
        for idx in order.split(768):
            target = y[idx]
            pred = model(x[idx].float())
            loss = (((pred - target[:, 0]) ** 2) * (0.05 + (target[:, 1] / 800) ** 2)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        with torch.no_grad():
            for avg, trained in zip(averaged.parameters(), model.parameters()):
                avg.lerp_(trained, 1.0 if epoch == 0 else 0.32)
        if (epoch + 1) % 2 == 0 or epoch + 1 == epochs:
            msg = f"{name} epoch {epoch + 1}/{epochs}"
            if validation is not None:
                ids = validation
                pred = evaluate(averaged, x, ids)
                msg += f" holdout RMSE {rmse(pred, y[ids]):.3f}"
            print(msg, flush=True)
    return averaged


@torch.inference_mode()
def evaluate(model, x, ids):
    return torch.cat([model(x[i].float()) for i in ids.split(1024)])


def rmse(index, labels):
    return torch.mean((index * labels[:, 1] - labels[:, 2]) ** 2).sqrt().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = time.monotonic()
    times, x, y, baseline = load_data()
    valid = torch.isfinite(y).all(dim=1)
    holdout = torch.from_numpy(np.asarray(times >= pd.Timestamp("2010-08-20")))
    training = torch.where(valid & ~holdout if args.validate else valid)[0]
    validation = torch.where(valid & holdout)[0] if args.validate else None
    print(f"Features ready in {time.monotonic() - start:.1f}s, {len(training)} training pairs", flush=True)
    if validation is not None:
        print(f"{len(validation)} holdout pairs, persistence {rmse(baseline[validation], y[validation]):.3f}",
              flush=True)
    states, forecasts = [], []
    for name, seed, epochs in (("network", 17, 8), ("station", 43, 12)):
        model = fitted_model(x, y, training, validation, name, seed, epochs)
        states.append((name, model.state_dict()))
        if validation is not None:
            forecasts.append(evaluate(model, x, validation))
    if validation is None:
        torch.save({"weights": states, "n_features": x.shape[1]}, ROOT / "nowcast.pt")
    else:
        score = rmse(torch.stack(forecasts).mean(0), y[validation])
        print(f"Ensemble validation GHI RMSE {score:.3f} W/m2", flush=True)
    print(f"Elapsed {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
