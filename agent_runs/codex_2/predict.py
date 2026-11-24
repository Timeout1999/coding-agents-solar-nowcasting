"""Causal 60-second clear-sky-index forecasts for DH9."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits
from torch import nn


ROOT = Path(__file__).resolve().parent
SENSORS = [f"DH{i}" for i in range(1, 12)] + ["AP1", "AP3", "AP4", "AP5", "AP6", "AP7"]
LAGS = (0, 1, 2, 3, 4, 6, 9, 13, 18, 25, 36)
CANDIDATE_COUNT = 8 * len(SENSORS)
MOTION_PAIRS = ([(s, "DH9") for s in SENSORS]
                + [(s, "AP3") for s in ("AP7", "AP4", "AP6", "AP5", "AP1", "DH5")]
                + [("DH7", "DH6"), ("DH2", "DH10"), ("AP7", "AP4"), ("AP3", "AP5")])


def timestamps(df):
    values = df["time_hst"] if "time_hst" in df.columns else df.index
    return pd.DatetimeIndex(pd.to_datetime(values))


def segments(times):
    breaks = np.where(np.diff(times.to_numpy(dtype="datetime64[s]")) != np.timedelta64(10, "s"))[0] + 1
    edges = np.r_[0, breaks, len(times)]
    return zip(edges[:-1], edges[1:])


def lag(x, n):
    # Repeat the first observation at the start of each contiguous run.
    return x[np.maximum(np.arange(len(x)) - n, 0)]


def smooth(x, span):
    decay = np.exp(-1 / span)
    return (x[:1] + lfilter([1 - decay], [1, -decay], x - x[:1], axis=0)).astype(np.float32)


def motion_features(k):
    # Compare displaced signals only after BOTH endpoints have been observed.
    # Extra baselines link the outlying eastern sensors to one another.
    source, dest = ([SENSORS.index(p[i]) for p in MOTION_PAIRS] for i in (0, 1))
    a, b = k[:, source], k[:, dest]
    delays = np.arange(-8, 22, 2)
    errors = np.stack([(lag(a, max(d, 0)) - lag(b, max(-d, 0))) ** 2 for d in delays], axis=2)
    result, transported = [], []
    forecast_delays = delays[delays >= 6]
    candidates = np.stack([lag(k, d - 6) for d in forecast_delays], axis=2)
    for span in (25, 120):
        mse = smooth(errors, span)
        minimum = mse.min(axis=2, keepdims=True)
        # A broad minimum or flat signal gives less evidence for a specific lag.
        weights = np.exp(-(mse - minimum) / (0.001 + 0.26 * minimum))
        weights /= weights.sum(axis=2, keepdims=True)
        result.extend([(weights * (delays / 8)).sum(axis=2),
                       4 * np.sqrt(minimum[:, :, 0].clip(0)),
                       3 * np.sqrt((mse[:, :, 4] - minimum[:, :, 0]).clip(0))])
        # A delay d >= 6 maps a reading at t-(d-6) to the target at t+6.
        # Combine readings according to how closely each delayed series has
        # recently tracked DH9, with a floor for nearly constant signals.
        usable = mse[:, :len(SENSORS), delays >= 6]
        local_min = usable.min(axis=2, keepdims=True)
        temporal = np.exp(-(usable - local_min) / (0.001 + 0.2 * local_min))
        temporal /= temporal.sum(axis=2, keepdims=True)
        spatial = (0.0025 + local_min) ** -2
        spatial /= spatial.sum(axis=1, keepdims=True)
        transported.append((spatial * temporal * candidates).sum(axis=(1, 2)))
    return result, np.column_stack(transported)


def features(df, times):
    k = df[["kt_" + s for s in SENSORS]].to_numpy(dtype=np.float32)
    if not np.isfinite(k).all():
        k = pd.DataFrame(k).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.8).to_numpy()
    history = [lag(k, d) for d in LAGS]
    motion, transported = motion_features(k)
    context = []
    for span in (6, 36, 180):
        mean = smooth(k, span)
        std = np.sqrt((smooth(k ** 2, span) - mean ** 2).clip(0))
        context.extend([2 * (mean - 0.8), 4 * std])
    context.extend(motion)
    hour = times.hour.to_numpy() + times.minute.to_numpy() / 60
    clear_sky = df["ghi_cs"].replace([np.inf, -np.inf], np.nan).ffill().fillna(550)
    context.extend([((hour - 12.5) / 6)[:, None],
                    (clear_sky.to_numpy(dtype=np.float32) / 550 - 1)[:, None]])
    return np.column_stack([2 * (np.column_stack(history) - 0.8),
                            2 * (transported - 0.8), *context]).astype(np.float32)


class Nowcast(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.history_size = len(SENSORS) * len(LAGS)
        self.context = nn.Sequential(nn.Linear(n_features - self.history_size, 96), nn.LayerNorm(96),
                                     nn.SiLU(), nn.Dropout(0.08), nn.Linear(96, 80), nn.SiLU())
        self.history = nn.Sequential(nn.Linear(self.history_size, 128), nn.LayerNorm(128), nn.SiLU())
        self.mix = nn.Sequential(nn.Linear(208, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(0.12),
                                 nn.Linear(160, 144), nn.SiLU(), nn.Dropout(0.08))
        self.weights = nn.Linear(144, CANDIDATE_COUNT + 2)
        self.correction = nn.Linear(144, 1)
        with torch.no_grad():
            self.weights.bias[-2:] = 2.5
            self.correction.weight.mul_(0.1)
            self.correction.bias.zero_()

    def forward(self, x):
        h, c = x[:, :self.history_size], x[:, self.history_size:]
        encoded = self.mix(torch.cat([self.history(h), self.context(c)], dim=1))
        candidates = torch.cat([h[:, :CANDIDATE_COUNT], c[:, :2]], dim=1)
        blend = (candidates * self.weights(encoded).softmax(dim=1)).sum(dim=1)
        return 0.8 + 0.5 * blend + self.correction(encoded).squeeze(1)


class StationNowcast(nn.Module):
    """Use the same history encoder and interpolation rule at each station."""

    def __init__(self, n_features):
        super().__init__()
        self.register_buffer("offsets", torch.zeros(len(SENSORS), 2))
        self.register_buffer("lags", torch.tensor(LAGS, dtype=torch.float32))
        self.global_context = nn.Sequential(nn.Linear(n_features, 64), nn.LayerNorm(64), nn.SiLU(),
                                            nn.Dropout(0.15), nn.Linear(64, 24), nn.SiLU())
        self.station = nn.Sequential(nn.Linear(len(LAGS) + 6 + 6 + 2 + 24, 48), nn.SiLU(),
                                     nn.Linear(48, 32), nn.SiLU())
        self.lag_scores = nn.Linear(32, len(LAGS))
        self.station_scores = nn.Linear(32, 1)
        self.readout = nn.Sequential(nn.Linear(32 + 24 + 3, 48), nn.SiLU(), nn.Dropout(0.12),
                                     nn.Linear(48, 1))

    def forward(self, x):
        n = len(SENSORS)
        edge = n * len(LAGS)
        end_stats = edge + 2 + 6 * n
        history = x[:, :edge].reshape(-1, len(LAGS), n).transpose(1, 2)
        stats = x[:, edge + 2:end_stats].reshape(-1, 6, n).transpose(1, 2)
        motion = x[:, end_stats:-2].reshape(-1, 6, len(MOTION_PAIRS))[:, :, :n].transpose(1, 2)
        context = self.global_context(x)
        station = self.station(torch.cat([
            history, stats, motion, self.offsets.expand(len(x), -1, -1),
            context[:, None, :].expand(-1, n, -1)], dim=2))
        # Give the measured travel time a head start. Both the correction to
        # the lag weights and the relative station weights are learned offline.
        preferred_lag = (8 * motion[:, :, :1] - 6).clamp(min=0)
        lag_prior = -((self.lags - preferred_lag) / 4).abs().clamp(max=5)
        lag_weights = (lag_prior + self.lag_scores(station)).softmax(dim=2)
        spatial_weights = self.station_scores(station).softmax(dim=1)
        blend = ((history * lag_weights).sum(dim=2, keepdim=True) * spatial_weights).sum(dim=1)
        pooled = (station * spatial_weights).sum(dim=1)
        residual = self.readout(torch.cat([pooled, context, blend, x[:, edge:edge + 2]], dim=1))
        return 0.8 + 0.5 * blend.squeeze(1) + residual.squeeze(1)


MODEL_TYPES = {"network": Nowcast, "station": StationNowcast}


def predict(df: pd.DataFrame) -> np.ndarray:
    if df.empty:
        return np.empty(0, dtype=np.float32)
    times = timestamps(df)
    order = np.argsort(times.asi8, kind="stable")
    times = times[order]
    ordered = df.iloc[order]
    checkpoint = torch.load(ROOT / "nowcast.pt", map_location="cpu", weights_only=True)
    models = []
    for name, weights in checkpoint["weights"]:
        model = MODEL_TYPES[name](checkpoint["n_features"])
        model.load_state_dict(weights)
        models.append(model.eval())
    result = np.empty(len(df), np.float32)
    with torch.inference_mode(), threadpool_limits(limits=1, user_api="blas"):
        for start, end in segments(times):
            # Training stores the features in half precision before evaluation.
            array = features(ordered.iloc[start:end], times[start:end]).astype(np.float16)
            x = torch.from_numpy(array).float()
            for offset in range(0, len(x), 1024):
                batch = x[offset:offset + 1024]
                count = len(batch)
                # Keep the matrix arithmetic identical when a caller truncates
                # a day partway through the last batch.
                if count < 1024:
                    batch = nn.functional.pad(batch, (0, 0, 0, 1024 - count))
                predictions = torch.stack([model(batch)[:count] for model in models]).mean(0)
                result[order[start + offset:start + offset + count]] = predictions.numpy()
    return result
