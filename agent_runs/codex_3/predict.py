from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SENSORS = [f"DH{i}" for i in range(1, 12)] + ["AP1", "AP3", "AP4", "AP5", "AP6", "AP7"]
TARGET = SENSORS.index("DH9")
STRIDE = 6
MAX_LAG = 22
WINDOWS = (30, 120, 360)
LAG_SAMPLES = (0, 3, 6, 10, 16)
OUTPUTS = (("DH9", 6), ("DH9", 3), ("DH9", 9), ("DH4", 6),
           ("DH7", 6), ("DH6", 6), ("AP3", 6), ("DH2", 6))
HISTORY_LAGS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22)
HISTORY_WINDOWS = ((0, 12), (12, 12), (24, 24), (48, 48), (96, 84))
HISTORY_CHANNELS = len(HISTORY_LAGS) + len(HISTORY_WINDOWS) + 3


def _cumulative(x):
    return np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, axis=0, dtype=np.float64)])


def _trailing_mean(cumulative, width, ends):
    starts = np.maximum(0, ends - width + 1)
    return ((cumulative[ends + 1] - cumulative[starts]) /
            (ends - starts + 1)[:, None]).astype("float32")


# Candidate cloud motion is evaluated against recently arrived observations.
BANK_AGES = np.array([0, 2, 5, 9, 14])
BANK_TARGETS = [TARGET, *[SENSORS.index(s) for s in ("DH2", "DH3", "DH4", "DH6", "DH7", "DH10")]]


@lru_cache(maxsize=2)
def _transport_bank(coordinates):
    xy = np.frombuffer(coordinates, dtype=np.float32).reshape(-1, 2)
    age = np.repeat(BANK_AGES, len(xy))
    pos = np.tile(xy, (len(BANK_AGES), 1))
    target_xy = xy[BANK_TARGETS]
    time_kernel = np.exp(-np.abs(age[:, None] - age) / 40)
    time_target = np.exp(-(age[:, None] + 6) / 40)
    filters, velocities = [], []
    for theta in np.arange(24) * (np.pi / 12):
        direction = np.array([np.cos(theta), np.sin(theta)])
        normal = np.array([-direction[1], direction[0]])
        along = pos @ direction
        cross = pos @ normal
        for speed in (0.14, 0.22, 0.32, 0.44, 0.58, 0.76, 1.0, 1.35, 1.8):
            # Transport all sampled locations to t + 60 s. Distances in
            # these coordinates enter a Matern 3/2 spatial covariance.
            moved = (along + speed * (age + 6)) / 1.8
            target_along = target_xy @ direction / 1.8
            for cross_scale in (1.8, 4.0):
                r = np.hypot(moved[:, None] - moved, (cross[:, None] - cross) / cross_scale)
                k = (1 + r) * np.exp(-r) * time_kernel
                k.flat[::len(k) + 1] += 0.035
                r = np.hypot(moved[:, None] - target_along,
                             (cross[:, None] - target_xy @ normal) / cross_scale)
                to_target = (1 + r) * np.exp(-r) * time_target
                rhs = np.column_stack([to_target, np.ones(len(age))])
                solved = np.linalg.solve(k, rhs)
                weights, constant = solved[:, :-1], solved[:, -1:]
                weights += constant * (1 - weights.sum(0)) / constant.sum()
                filters.append(weights)
                velocities.append(direction * speed)
    matrix = np.stack(filters, axis=1).reshape(len(pos), -1)
    return matrix.astype(np.float32), np.array(velocities, dtype=np.float32)


def _transport_features(x, xy, row):
    with threadpool_limits(limits=2, user_api="blas"):
        matrix, velocity = _transport_bank(np.ascontiguousarray(xy, dtype=np.float32).tobytes())
        history = x[np.maximum(0, row[:, None] - BANK_AGES)].reshape(len(row), -1)
        # A fixed matrix multiplication shape also makes rounding independent
        # of how many later timestamps the caller supplies.
        padded = np.pad(history, ((0, -len(row) % 128), (0, 0)))
        filtered = padded.reshape(-1, 128, matrix.shape[0]) @ matrix
        candidates = filtered.reshape(-1, len(velocity), len(BANK_TARGETS))[:len(row)]
    target = np.ascontiguousarray(candidates[:, :, 0])
    # At t, the most recent verifiable forecast was issued at t - 60 s.
    loss = np.zeros_like(target)
    local_loss = np.zeros_like(target)
    if len(row) > 6:
        error = candidates[:-6] - x[6:, None, BANK_TARGETS]
        np.square(error, out=error)
        local_loss[6:] = error[:, :, 0]
        loss[6:] = 0.5 * local_loss[6:] + 0.5 * error.mean(2)
    features = []
    for width, errors in ((24, loss), (72, loss), (180, loss), (480, loss), (120, local_loss)):
        risk = _trailing_mean(_cumulative(errors), width, row)
        best = risk.min(1, keepdims=True)
        temperature = 0.0005 + 0.14 * best + 0.02 * (risk.mean(1, keepdims=True) - best)
        posterior = np.exp(-(risk - best) / temperature)
        posterior /= posterior.sum(1, keepdims=True)
        mean = (posterior * target).sum(1, keepdims=True)
        spread = np.sqrt((posterior * np.square(target - mean)).sum(1, keepdims=True))
        features.extend([mean, spread, np.sqrt(best),
                         (posterior * velocity[:, 0]).sum(1, keepdims=True),
                         (posterior * velocity[:, 1]).sum(1, keepdims=True)])
    return features


def _motion(x, xy, anchors):
    # Orient target pairs toward DH9 so positive delays represent upstream stations.
    pairs = [(i, TARGET) for i in range(len(SENSORS)) if i != TARGET]
    for i in range(len(SENSORS)):
        if i == TARGET:
            continue
        for j in range(i):
            if j != TARGET and np.linalg.norm(xy[i] - xy[j]) <= 5.0:
                pairs.append((j, i))

    offsets = np.arange(-MAX_LAG, MAX_LAG + 1)
    row = np.arange(len(x))[:, None]
    past = np.maximum(row - np.arange(MAX_LAG + 1), 0)
    delay = np.empty((len(WINDOWS), len(anchors), len(pairs)), dtype=np.float32)
    weight = np.empty_like(delay)
    summaries = [[] for _ in WINDOWS]
    for p, (i, j) in enumerate(pairs):
        positive = np.abs(x[past, i] - x[:, j:j + 1])
        negative = np.abs(x[past[:, 1:], j] - x[:, i:i + 1])
        error = np.concatenate([negative[:, ::-1], positive], axis=1)
        accumulated = _cumulative(error)
        for w, width in enumerate(WINDOWS):
            curve = _trailing_mean(accumulated, width, anchors)
            k = np.argmin(curve, axis=1)
            n = np.arange(len(k))
            best = curve[n, k]
            left = curve[n, np.maximum(0, k - 1)] - best
            right = curve[n, np.minimum(len(offsets) - 1, k + 1)] - best
            correction = 0.5 * (left - right) / (left + right + 1e-6)
            lag = offsets[k] + correction
            delay[w, :, p] = lag
            strength = np.maximum(curve.mean(axis=1) - best, 0)
            weight[w, :, p] = (strength / (0.035 + best)) ** 1.5
            if j == TARGET:
                summaries[w].extend([lag / 12, best * 3, strength * 4])
                if w < 2:
                    summaries[w].extend(((curve[:, MAX_LAG + l] - best) * 5
                                         for l in LAG_SAMPLES))

    dx, dy = np.array([xy[j] - xy[i] for i, j in pairs]).T
    all_features, fitted, tracks = [], [], []
    for w in range(len(WINDOWS)):
        weights = weight[w] / (1 + 0.04 * (dx * dx + dy * dy))
        # A translating shadow gives a time delay approximately linear in the
        # east/north displacement. Downweight ambiguous and inconsistent pairs.
        for iteration in range(2):
            a = (weights * dx**2).sum(1) + 0.04
            b = (weights * dx * dy).sum(1)
            c = (weights * dy**2).sum(1) + 0.04
            u = (weights * dx * delay[w]).sum(1)
            v = (weights * dy * delay[w]).sum(1)
            det = a * c - b * b
            sx, sy = (u * c - v * b) / det, (v * a - u * b) / det
            residual = delay[w] - sx[:, None] * dx - sy[:, None] * dy
            if iteration == 0:
                weights = weights / (1 + (residual / 2.0) ** 2)
        station_offsets = xy[TARGET] - xy
        fitted.append(sx[:, None] * station_offsets[:, 0] + sy[:, None] * station_offsets[:, 1])
        speed_inverse = np.maximum(0.18, np.hypot(sx, sy))[:, None]
        cross = (sx[:, None] * station_offsets[:, 1] - sy[:, None] * station_offsets[:, 0]) / speed_inverse
        tracks.append((speed_inverse, cross))
        err = (weights * np.abs(residual)).sum(1) / (0.01 + weights.sum(1))
        all_features.extend([sx, sy, err / 3, *summaries[w]])
    target_delays = np.zeros_like(fitted[0])
    target_delays[:, [i for i in range(len(SENSORS)) if i != TARGET]] = delay[1, :, :len(SENSORS)-1]
    local_geometry = np.concatenate([a for w in range(2) for a in
                                     (fitted[w] / 12, tracks[w][1] / 4)], axis=1)
    return (np.column_stack([*all_features, local_geometry]),
            (fitted[0], fitted[1], target_delays), tracks[:2])


def _features(frame, times, xy):
    x = frame[["kt_" + s for s in SENSORS]].to_numpy(np.float32, copy=True)
    if not np.isfinite(x).all():
        x[~np.isfinite(x)] = np.nan
        x = pd.DataFrame(x).ffill().fillna(0.8).to_numpy(np.float32)
    row = np.arange(len(x))
    anchors = row[::STRIDE]
    slow, delays, tracks = _motion(x, xy, anchors)
    current = [x[np.maximum(0, row - lag)] for lag in HISTORY_LAGS]
    accumulated = _cumulative(x)
    for lag, width in HISTORY_WINDOWS:
        current.append(_trailing_mean(accumulated, width, np.maximum(0, row - lag)))
    # Sample each source's time series at the arrival time inferred from past motion.
    station = np.arange(x.shape[1])
    interpolations = []
    for scale, lag_est in enumerate(delays):
        take = np.clip(lag_est[row // STRIDE] - 6, 0, MAX_LAG)
        step = take.astype(int)
        frac = take - step
        aligned = ((1 - frac) * x[np.maximum(0, row[:, None] - step), station] +
                   frac * x[np.maximum(0, row[:, None] - step - 1), station])
        current.append(aligned)
        if scale < len(tracks):
            slowness, cross = tracks[scale]
            # Distance between the target shadow and the closest available
            # observation on each source's estimated trajectory, in 100 m.
            along = np.maximum(6 - lag_est, 0) / slowness
            for along_width, cross_width in ((1, 1.5), (1.5, 3.5), (2.5, 2.5)):
                cost = (along / along_width)**2 + (cross / cross_width)**2 + np.maximum(lag_est - 6, 0) / 18
                wt = np.exp(-0.5 * (cost - cost.min(axis=1, keepdims=True)))
                wt /= wt.sum(axis=1, keepdims=True)
                interpolations.append((wt[row // STRIDE] * aligned).sum(axis=1, keepdims=True))
    sun = np.nan_to_num(frame["zenith"].to_numpy(np.float32), nan=50.0) / 80
    hour = (times.hour.to_numpy() + times.minute.to_numpy() / 60 - 12.5) / 6
    current.extend([sun[:, None], hour[:, None], *interpolations, *_transport_features(x, xy, row)])
    slow_parts = [slow]
    network = np.stack([x.mean(1), x.std(1), x.min(1), x.max(1),
                        np.abs(x - x[np.maximum(0, row - 1)]).mean(1)], axis=1)
    network_sum = _cumulative(network)
    for width in (12, 60, 180, 480):
        slow_parts.append(_trailing_mean(network_sum, width, anchors))
    return (np.concatenate(current, axis=1).astype(np.float16),
            np.concatenate(slow_parts, axis=1).astype(np.float16))


def _segments(df):
    times = pd.DatetimeIndex(pd.to_datetime(df["time_hst"] if "time_hst" in df else df.index))
    order = np.argsort(times, kind="stable")
    times = times.take(order)
    gaps = np.flatnonzero((times[1:] - times[:-1]) != pd.Timedelta(seconds=10)) + 1
    for indices in np.split(np.arange(len(df)), gaps):
        if len(indices):
            loc = order[indices]
            yield loc, df.iloc[loc], times.take(indices)


class ForecastNet(nn.Module):
    def __init__(self, nfast):
        super().__init__()
        self.pair_widths = (3 + len(LAG_SAMPLES), 3 + len(LAG_SAMPLES), 3)
        self.station_id = nn.Parameter(torch.randn(len(SENSORS), 4) * 0.2)
        self.context = nn.Sequential(nn.Linear(29, 16), nn.SiLU())
        # Score stations with one shared function. Each head can average the
        # recent histories of a different group of influential stations.
        self.attention = nn.Sequential(nn.Linear(sum(self.pair_widths) + 4 + 4 + 16, 24),
                                       nn.SiLU(), nn.Dropout(0.12), nn.Linear(24, 6))
        self.history = nn.Sequential(nn.Dropout(0.10), nn.Linear(nfast, 100),
                                     nn.LayerNorm(100), nn.SiLU())
        self.body = nn.Sequential(nn.Linear(100 + 16 + 6 * HISTORY_CHANNELS, 112), nn.LayerNorm(112),
                                  nn.SiLU(), nn.Dropout(0.18), nn.Linear(112, 64), nn.SiLU(),
                                  nn.Linear(64, len(OUTPUTS)))

    def forward(self, fast, slow):
        n = len(SENSORS)
        hist = fast[:, :HISTORY_CHANNELS * n].reshape(-1, HISTORY_CHANNELS, n)
        fields, global_fields = [], []
        start = 0
        for width in self.pair_widths:
            global_fields.append(slow[:, start:start + 3])
            start += 3
            pairs = slow[:, start:start + (n - 1) * width].reshape(-1, n - 1, width)
            fields.append(torch.cat([pairs[:, :TARGET], torch.zeros_like(pairs[:, :1]),
                                     pairs[:, TARGET:]], dim=1))
            start += (n - 1) * width
        fields.append(slow[:, start:start + 4 * n].reshape(-1, 4, n).transpose(1, 2))
        global_fields.append(slow[:, start + 4 * n:])
        context = self.context(torch.cat(global_fields, dim=1))
        fields.extend([self.station_id.expand(len(fast), -1, -1), context[:, None].expand(-1, n, -1)])
        weights = torch.softmax(self.attention(torch.cat(fields, dim=2)), dim=1)
        pooled = torch.bmm(hist, weights).flatten(1)
        return self.body(torch.cat([self.history(fast), context, pooled], dim=1))


@torch.inference_mode()
def predict(df: pd.DataFrame) -> np.ndarray:
    """Return the 60-second-ahead DH9 clear-sky index in input row order."""
    result = np.empty(len(df), dtype=np.float32)
    if not len(df):
        return result
    state = torch.load(ROOT / "nowcast.pt", map_location="cpu", weights_only=True)
    fm, fs, sm, ss = state["scaling"]
    models = []
    for weights in state["models"]:
        model = ForecastNet(len(fm))
        model.load_state_dict(weights)
        models.append(model.eval())
    xy = state["xy"].numpy()
    for loc, frame, times in _segments(df):
        fast, slow = _features(frame, times, xy)
        slow = (torch.from_numpy(slow).float() - sm) / ss
        for start in range(0, len(fast), 256):
            stop = min(len(fast), start + 256)
            indices = np.minimum(start + np.arange(256), stop - 1)
            f = (torch.from_numpy(fast[indices]).float() - fm) / fs
            s = slow[indices // STRIDE]
            pred = torch.stack([model(f, s)[:stop-start, 0] for model in models]).mean(0)
            result[loc[start:stop]] = (pred * 0.3 + 0.8).clamp(0, 2).numpy()
    return result
