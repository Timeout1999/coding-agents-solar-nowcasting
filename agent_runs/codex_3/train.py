"""Fit the submitted model, optionally evaluating the same recipe on a time holdout."""
import argparse
import math
import time
from copy import deepcopy

import numpy as np
import pandas as pd
import torch

from predict import (ForecastNet, OUTPUTS, ROOT, SENSORS, STRIDE, TARGET,
                     _features, _segments)

EPOCHS = 12
SEEDS = (271, 941)
BATCH = 768


def prepare():
    stations = pd.read_csv(ROOT / "data/stations.csv").set_index("station").loc[SENSORS]
    lat = stations.lat.to_numpy()
    lon = stations.lon.to_numpy()
    # Local east/north displacement in units of 100 m.
    xy = np.column_stack([(lon - lon[TARGET]) * 1113.2 * np.cos(np.deg2rad(lat[TARGET])),
                          (lat - lat[TARGET]) * 1113.2]).astype(np.float32)
    columns = ["time_hst", "zenith", "ghi_cs", "ghi_DH9", *["kt_" + s for s in SENSORS]]
    frame = pd.read_csv(ROOT / "data/train.csv", usecols=columns,
                        index_col="time_hst", parse_dates=["time_hst"])
    fast, slow, maps, labels, weights, baseline, measured, dates = [], [], [], [], [], [], [], []
    offset = 0
    for _, day, times in _segments(frame):
        f, s = _features(day, times, xy)
        count = len(day) - 6
        if count <= 0:
            continue
        row = np.arange(count)
        truth = []
        for sensor, horizon in OUTPUTS:
            target = day["kt_" + sensor].to_numpy()[np.minimum(row + horizon, len(day) - 1)].copy()
            target[row + horizon >= len(day)] = np.nan
            truth.append(target)
        fast.append(f[:count])
        slow.append(s)
        maps.append(offset + row // STRIDE)
        offset += len(s)
        labels.append(np.column_stack(truth))
        weights.append(day.ghi_cs.to_numpy()[6:])
        measured.append(day.ghi_DH9.to_numpy()[6:])
        baseline.append(day.kt_DH9.to_numpy()[:count])
        dates.append(np.full(count, times[0].strftime("%Y%m%d"), dtype=np.int32))
        if len(fast) % 10 == 0:
            print(f"Prepared {len(fast)} segments", flush=True)
    arrays = [torch.from_numpy(np.concatenate(parts)) for parts in
              (fast, slow, maps, labels, weights, baseline, measured, dates)]
    return xy, arrays


def fit(arrays, train, valid):
    fast, slow, lookup, labels, clear, persistence, measured, _ = arrays
    # Subsampling keeps the scaler calculation small. Every fitted statistic is train-only.
    sample = train[::9]
    fscale, fmean = torch.std_mean(fast[sample].float(), dim=0)
    sscale, smean = torch.std_mean(slow[lookup[sample]].float(), dim=0)
    fscale = fscale.clamp_min(0.06)
    sscale = sscale.clamp_min(0.08)
    scaling = (fmean, fscale, smean, sscale)
    context = (slow.float() - smean) / sscale
    target = (labels.float() - 0.8) / 0.3
    valid_target = torch.isfinite(target)
    target = target.nan_to_num()
    weights = 0.06 + (clear.float() / 850).square()
    task_weights = torch.tensor([1, 0.18, 0.18, 0.12, 0.12, 0.12, 0.12, 0.12])
    ensemble, forecasts = [], []

    def score(pred):
        return (pred * clear[valid] - measured[valid]).square().mean().sqrt().item()

    if len(valid):
        print(f"Holdout rows {len(valid)}, smart persistence {score(persistence[valid]):.4f}", flush=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = ForecastNet(fast.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0014, weight_decay=0.015)
        avg = None
        for epoch in range(EPOCHS):
            model.train()
            start = time.monotonic()
            rate = 0.00012 + 0.00128 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1))) / 2
            for group in optimizer.param_groups:
                group["lr"] = rate
            for indices in train[torch.randperm(len(train))].split(BATCH):
                f = (fast[indices].float() - fmean) / fscale
                pred = model(f, context[lookup[indices]])
                losses = (pred - target[indices]).square() * valid_target[indices] * task_weights
                loss = (losses.sum(1) * weights[indices]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
            if epoch >= EPOCHS - 8:
                if avg is None:
                    avg = deepcopy(model.state_dict())
                else:
                    for name, param in model.state_dict().items():
                        avg[name].lerp_(param, 1 / (epoch - (EPOCHS - 8) + 1))
            if (epoch + 1) % 4 == 0:
                print(f"Seed {seed}, epoch {epoch + 1}, {time.monotonic()-start:.1f}s", flush=True)
        ensemble.append(avg)
        if len(valid):
            model.load_state_dict(avg)
            model.eval()
            with torch.inference_mode():
                forecasts.append(torch.cat([model((fast[v].float() - fmean) / fscale,
                                                  context[lookup[v]])[:, 0] for v in valid.split(2048)]))
    if len(valid):
        pred = (torch.stack(forecasts).mean(0) * 0.3 + 0.8).clamp(0, 2)
        print(f"Ensemble holdout RMSE {score(pred):.5f} W/m2", flush=True)
    return {"scaling": scaling, "models": ensemble}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true", help="also score the final 12 training days")
    args = parser.parse_args()
    torch.set_num_threads(4)
    xy, arrays = prepare()
    rows = torch.arange(len(arrays[0]))
    if args.validate:
        earlier = arrays[-1] < 20100820
        fit(arrays, rows[earlier], rows[~earlier])
    state = fit(arrays, rows, rows[:0])
    state["xy"] = torch.from_numpy(xy)
    torch.save(state, ROOT / "nowcast.pt")
    print("Saved nowcast.pt", flush=True)


if __name__ == "__main__":
    main()

