"""Causal 60-second forecasts for Kalaeloa station DH9."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
SENSORS = [f"DH{i}" for i in range(1, 12)] + ["AP1", "AP3", "AP4", "AP5", "AP6", "AP7"]
TARGET = SENSORS.index("DH9")
CHECKS = [SENSORS.index(s) for s in ("DH1", "DH2", "DH4", "DH8", "DH9", "AP1", "AP3", "AP5")]
FLOW_LAGS = [0, 1, 2, 3, 5, 8, 12, 18, 26]
SPEEDS = [1.5, 3., 4.5, 6., 8., 10.5, 14., 19.]
N_FLOW = len(SPEEDS) * 16 + 1
N_FILTER = 64


def geometry():
    """Ordinary kriging in a moving frame for each candidate shadow velocity."""
    sites = pd.read_csv(ROOT / "data" / "stations.csv").set_index("station").loc[SENSORS]
    x = (sites.lon - sites.lon.iloc[TARGET]) * (111200 * np.cos(np.deg2rad(sites.lat.mean())))
    y = (sites.lat - sites.lat.iloc[TARGET]) * 111200
    xy = np.column_stack([x, y])
    past = np.tile(xy, (len(FLOW_LAGS), 1))
    times = np.repeat(-10 * np.array(FLOW_LAGS), len(xy))
    locations = np.vstack([xy[CHECKS], xy[TARGET]])
    horizons = np.array([30] * len(CHECKS) + [60])
    angles = np.arange(16) * (2 * np.pi / 16)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    velocities = np.vstack([[0., 0.]] + [v * directions for v in SPEEDS])
    maps = []

    def covariance(a, b, t, u):
        dist2 = np.square(a[:, None, :] - b[None, :, :]).sum(axis=2)
        return np.exp(-(dist2 / 160.**2) ** .7 - np.abs(t[:, None] - u) / 260.)

    for velocity in velocities:
        moved = past - times[:, None] * velocity
        future = locations - horizons[:, None] * velocity
        kernel = covariance(moved, moved, times, times)
        kernel.flat[::len(times) + 1] += .022
        rhs = covariance(moved, future, times, horizons)
        weights = solve(kernel, np.column_stack([rhs, np.ones(len(times))]), assume_a="pos")
        w, unit = weights[:, :-1], weights[:, -1:]
        maps.append(w + unit * ((1 - w.sum(axis=0)) / unit.sum()))
    return np.stack(maps, axis=1).astype("float32")


def lag(x, n):
    if not n:
        return x
    return np.concatenate((np.repeat(x[:1], min(n, len(x)), axis=0), x[:max(0, len(x)-n)]))


def smooth(x, steps):
    """One-sided exponential average, initialized with the first observation."""
    a = np.exp(-1. / steps)
    result, _ = lfilter([1.-a], [1., -a], x, axis=0, zi=a*x[:1].astype("float64"))
    return result.astype("float32")


def index_values(frame):
    return np.ascontiguousarray(frame[["kt_" + s for s in SENSORS]].ffill().fillna(.8),
                                dtype="float32")


def station_history(kt):
    centre = smooth(kt.mean(axis=1, keepdims=True), 30)
    signals = np.column_stack([lag(kt, n) - centre for n in (0, 2, 5, 10, 18)])
    return signals, centre


def day_features(frame, times, maps, bank):
    kt = index_values(frame)
    # An input at time s is mapped to predictions valid at s+30 and s+60.
    history = np.column_stack([lag(kt, n) for n in FLOW_LAGS])
    # Fixed-size products also keep floating-point rounding stable for prefixes.
    block_size = 256
    work = np.zeros((block_size, history.shape[1]), dtype="float32")
    signals, centre = station_history(kt)
    signal_work = np.zeros((block_size, signals.shape[1]), dtype="float32")
    empirical = np.empty((len(kt), bank.shape[1]), dtype="float32")
    filters = np.ascontiguousarray(maps.reshape(len(maps), -1))
    candidates = np.empty((len(kt), N_FLOW), dtype="float32")
    check_loss = np.zeros_like(candidates)
    for i in range(0, len(kt), block_size):
        size = min(block_size, len(kt)-i)
        work[:size] = history[i:i+size]
        signal_work[:size] = signals[i:i+size]
        empirical[i:i+size] = (signal_work @ bank)[:size] + centre[i:i+size]
        fields = (work @ filters).reshape(block_size, N_FLOW, len(CHECKS)+1)
        candidates[i:i+size] = fields[:size, :, -1]
        # Store 30-second errors at the verifying timestamp, three rows after issue.
        verified = min(size, max(0, len(kt)-i-3))
        for j, sensor in enumerate(CHECKS):
            observed = kt[i+3:i+3+verified, sensor:sensor+1]
            check_loss[i+3:i+3+verified] += (fields[:verified, :, j]-observed)**2 / len(CHECKS)
    target_loss = np.square(lag(candidates, 6) - kt[:, TARGET:TARGET+1])
    check_loss[:3] = .025
    target_loss[:6] = .04
    errors = [np.sqrt(smooth(check_loss, n)) for n in (5, 30, 150)]
    errors += [np.sqrt(smooth(target_loss, n)) for n in (18, 90)]
    empirical_loss = np.square(lag(empirical, 6) - kt[:, TARGET:TARGET+1])
    empirical_loss[:6] = .04
    empirical_errors = [np.sqrt(smooth(empirical_loss, n)) for n in (6, 30, 150)]
    recent = [lag(kt, n) for n in (0, 1, 2, 3, 4, 6, 9, 13, 18, 25)]
    context = []
    for n in (8, 45):
        avg = smooth(kt, n)
        context.extend([avg, np.sqrt(smooth(np.square(kt-avg), n))])
    for n in (0, 5, 13):
        error = np.square(lag(kt, n+6) - kt[:, TARGET:TARGET+1])
        error[:n+6] = .04
        context.append(np.sqrt(smooth(error, 45)))
    sun = frame.ghi_cs.to_numpy(dtype="float32") / 1000
    hour = (times.hour.to_numpy() + times.minute.to_numpy()/60. - 12.) / 6.
    past = np.column_stack(recent)
    weather = np.column_stack([*context, sun, hour])
    return (np.column_stack([candidates, *errors, past, weather, empirical, *empirical_errors]).astype("float16"),
            past.shape[1], weather.shape[1])


def timestamps(df):
    return pd.DatetimeIndex(pd.to_datetime(df["time_hst"] if "time_hst" in df else df.index))


def segments(times):
    cuts = np.flatnonzero((times[1:] - times[:-1]) != pd.Timedelta(seconds=10)) + 1
    return zip(np.r_[0, cuts], np.r_[cuts, len(times)])


class Nowcast(nn.Module):
    def __init__(self, n_past, n_weather):
        super().__init__()
        self.parts = (N_FLOW, 5*N_FLOW, n_past, n_weather, N_FILTER, 3*N_FILTER)
        self.wind = nn.Sequential(nn.Linear(5*N_FLOW + 3*N_FILTER + n_weather, 96), nn.LayerNorm(96),
                                  nn.SiLU(), nn.Linear(96, 72), nn.SiLU())
        self.logits = nn.Linear(72, N_FLOW)
        self.station_logits = nn.Linear(72, n_past)
        self.filter_logits = nn.Linear(72, N_FILTER)
        self.mix = nn.Linear(72, 3)
        self.state = nn.Sequential(nn.Linear(n_past+n_weather+72, 160), nn.LayerNorm(160),
                                   nn.SiLU(), nn.Dropout(.08))
        self.correction = nn.Sequential(nn.Linear(160+72+3, 96), nn.LayerNorm(96), nn.SiLU(),
                                        nn.Dropout(.08), nn.Linear(96, 1))
        self.modulation = nn.Linear(72, 160)

    def forward(self, features):
        forecasts, errors, past, weather, empirical, emp_errors = features.split(self.parts, dim=1)
        # Relative errors identify motion even when irradiance variability changes.
        scores = errors.reshape(-1, 5, N_FLOW)
        scores = (scores - scores.mean(2, keepdim=True)) / (.02 + scores.std(2, keepdim=True))
        relative = emp_errors.reshape(-1, 3, N_FILTER)
        relative = (relative-relative.mean(2, keepdim=True)) / (.015+relative.std(2, keepdim=True))
        wind = self.wind(torch.cat((scores.flatten(1), relative.flatten(1), weather), dim=1))
        logits = self.logits(wind) - .6*scores[:, 1] - .5*scores[:, 4]
        advected = (logits.softmax(dim=1) * forecasts).sum(dim=1, keepdim=True)
        upstream = (self.station_logits(wind).softmax(dim=1) * past).sum(dim=1, keepdim=True)
        preference = self.filter_logits(wind) - relative[:, 1] - relative[:, 2]
        filtered = (preference.softmax(dim=1) * empirical).sum(dim=1, keepdim=True)
        base = torch.cat([advected, upstream, filtered], dim=1)
        combined = (self.mix(wind).softmax(dim=1) * base).sum(dim=1, keepdim=True)
        state = self.state(torch.cat([(past-.8)*2.5, weather, wind], dim=1))
        state = state * (1 + self.modulation(wind).tanh())
        residual = self.correction(torch.cat([state, wind, base], dim=1))
        return (combined + .2*residual).squeeze(1)


def predict(df: pd.DataFrame) -> np.ndarray:
    """Return one DH9 clear-sky index forecast per input row, in input order."""
    if len(df) == 0:
        return np.empty(0, dtype="float32")
    ckpt = torch.load(ROOT / "nowcast.pt", map_location="cpu", weights_only=True)
    models = []
    for weights in ckpt["models"]:
        model = Nowcast(*ckpt["widths"])
        model.load_state_dict(weights)
        models.append(model.eval())
    times = timestamps(df)
    order = np.argsort(times, kind="stable")
    times = times[order]
    df = df.iloc[order]
    result = np.empty(len(df), dtype="float32")
    with threadpool_limits(limits=2), torch.inference_mode():
        maps = ckpt["maps"].numpy()
        bank = ckpt["bank"].numpy()
        for start, end in segments(times):
            feat, _, _ = day_features(df.iloc[start:end], times[start:end], maps, bank)
            for i in range(0, len(feat), 512):
                size = min(512, len(feat)-i)
                batch = torch.zeros(512, feat.shape[1])
                batch[:size] = torch.from_numpy(feat[i:i+size])
                p = torch.stack([model(batch).clamp(0, 2) for model in models]).mean(dim=0)
                result[order[start+i:start+i+size]] = p[:size].numpy()
    return result
