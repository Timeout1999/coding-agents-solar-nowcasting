"""Feature engineering shared by train.py and predict.py.

All features for row t are computed from rows <= t only (backward shifts and
trailing rolling windows inside contiguous 10-s segments).
"""
import numpy as np
import pandas as pd

SENSORS = ["DH1", "DH2", "DH3", "DH4", "DH5", "DH6", "DH7", "DH8", "DH9",
           "DH10", "DH11", "AP1", "AP3", "AP4", "AP5", "AP6", "AP7"]
TARGET = "DH9"
HORIZON = 6          # 6 x 10 s = 60 s
STEP_S = 10

# backward lags (in 10-s steps) used for every sensor
LAGS = [1, 2, 3, 4, 6, 9, 12, 18]
# trailing windows (in 10-s steps) for rolling statistics
WINDOWS = [3, 6, 18, 60]
FAR = ["AP1", "AP3", "AP4", "AP5", "AP6", "AP7", "DH5"]
EXTRA_LAGS = [15, 21, 24, 30, 36, 48]


def segment_ids(index: pd.DatetimeIndex) -> np.ndarray:
    """Contiguous runs of exactly-10-s spaced rows (new day or gap -> new segment)."""
    t = index.values.astype("datetime64[s]").astype(np.int64)
    brk = np.ones(len(t), dtype=bool)
    if len(t) > 1:
        brk[1:] = np.diff(t) != STEP_S
    return np.cumsum(brk)


def _gshift(a: np.ndarray, seg: np.ndarray, k: int) -> np.ndarray:
    """Shift 2-D/1-D array by k rows (k>0 -> past, k<0 -> future) within segments."""
    out = np.full_like(a, np.nan, dtype=np.float64)
    n = len(a)
    if k > 0:
        out[k:] = a[:n - k]
        bad = np.ones(n, dtype=bool)
        bad[k:] = seg[k:] != seg[:n - k]
    elif k < 0:
        k = -k
        out[:n - k] = a[k:]
        bad = np.ones(n, dtype=bool)
        bad[:n - k] = seg[:n - k] != seg[k:]
    else:
        return a.astype(np.float64).copy()
    out[bad] = np.nan
    return out


def _groll(df: pd.DataFrame, seg: np.ndarray, w: int, how: str) -> pd.DataFrame:
    r = df.groupby(seg, sort=False).rolling(w, min_periods=1)
    r = getattr(r, how)()
    r.index = r.index.droplevel(0)
    return r.loc[df.index] if not r.index.equals(df.index) else r


def build_features(df: pd.DataFrame, with_cmv: bool = True) -> pd.DataFrame:
    df = df.sort_index() if not df.index.is_monotonic_increasing else df
    idx = pd.DatetimeIndex(df.index)
    seg = segment_ids(idx)
    kt = df[[f"kt_{s}" for s in SENSORS]].to_numpy(np.float64)
    kt = np.clip(kt, 0.0, 2.0)
    j9 = SENSORS.index(TARGET)
    k9 = kt[:, [j9]]

    feats = {}
    for j, s in enumerate(SENSORS):
        feats[f"kt_{s}"] = kt[:, j]
        if s != TARGET:
            feats[f"d_{s}"] = kt[:, j] - kt[:, j9]

    for k in LAGS:
        lagged = _gshift(kt, seg, k)
        for j, s in enumerate(SENSORS):
            # lagged sensor value relative to current DH9 value
            feats[f"l{k}_{s}"] = lagged[:, j] - kt[:, j9]

    # longer lags for the far upwind (eastern) sensors, 3-step smoothed
    far = [SENSORS.index(s) for s in FAR]
    sm3 = pd.DataFrame(kt[:, far]).groupby(seg).rolling(3, min_periods=1).mean()
    sm3 = sm3.reset_index(level=0, drop=True).sort_index().to_numpy()
    for k in EXTRA_LAGS:
        lagged = _gshift(sm3, seg, k)
        for i, s in enumerate(FAR):
            feats[f"ls{k}_{s}"] = lagged[:, i] - kt[:, j9]

    # rolling statistics
    ktdf = pd.DataFrame(kt, index=np.arange(len(kt)), columns=SENSORS)
    for w in WINDOWS:
        mean = _groll(ktdf, seg, w, "mean").to_numpy()
        std = _groll(ktdf, seg, w, "std").to_numpy()
        for j, s in enumerate(SENSORS):
            feats[f"m{w}_{s}"] = mean[:, j] - kt[:, j9]
            if w >= 6:
                feats[f"s{w}_{s}"] = std[:, j]
    for w in [6, 18, 60]:
        sub = ktdf[[TARGET]]
        feats[f"max{w}_DH9"] = _groll(sub, seg, w, "max").to_numpy()[:, 0] - kt[:, j9]
        feats[f"min{w}_DH9"] = _groll(sub, seg, w, "min").to_numpy()[:, 0] - kt[:, j9]

    # network-wide summaries
    feats["net_mean"] = kt.mean(1)
    feats["net_std"] = kt.std(1)
    feats["net_min"] = kt.min(1)
    feats["net_max"] = kt.max(1)
    east = [SENSORS.index(s) for s in ["AP1", "AP3", "AP4", "AP5", "AP6", "AP7"]]
    feats["east_mean"] = kt[:, east].mean(1) - kt[:, j9]
    dk = kt - _gshift(kt, seg, 1)
    feats["net_absdiff"] = np.abs(dk).mean(1)
    dkdf = pd.DataFrame(np.abs(dk), columns=SENSORS)
    for w in [18, 60]:
        feats[f"var{w}_net"] = _groll(dkdf, seg, w, "mean").to_numpy().mean(1)

    # sun / time
    feats["zenith"] = df["zenith"].to_numpy(np.float64)
    feats["ghi_cs"] = df["ghi_cs"].to_numpy(np.float64)
    feats["dzen"] = feats["zenith"] - _gshift(feats["zenith"], seg, 6)
    tod = (idx.hour * 3600 + idx.minute * 60 + idx.second).to_numpy()
    feats["tod"] = tod / 3600.0
    feats["seg_pos"] = pd.Series(seg).groupby(seg).cumcount().to_numpy()

    if with_cmv:
        feats.update(cmv_features(kt, seg))

    X = pd.DataFrame(feats, index=df.index).astype(np.float32)
    return X


def make_target(df: pd.DataFrame):
    """kt_DH9(t+60s) - kt_DH9(t), and clear-sky GHI at t+60s (for weighting/scoring)."""
    seg = segment_ids(pd.DatetimeIndex(df.index))
    k9 = df[f"kt_{TARGET}"].to_numpy(np.float64)
    y_fut = _gshift(k9, seg, -HORIZON)
    cs_fut = _gshift(df["ghi_cs"].to_numpy(np.float64), seg, -HORIZON)
    return y_fut, cs_fut


# ---------------------------------------------------------------------------
# Cloud-motion features (rolling cross-correlation time lags)
# ---------------------------------------------------------------------------
# Station coordinates (lat, lon) copied from data/stations.csv
STATIONS = {
    "DH3": (21.31236, -158.08463), "DH4": (21.31303, -158.08505), "DH5": (21.31357, -158.08424),
    "DH10": (21.31183, -158.08554), "DH11": (21.31042, -158.08530), "DH9": (21.31268, -158.08688),
    "DH2": (21.31451, -158.08534), "DH1": (21.31533, -158.08700), "AP6": (21.30812, -158.07935),
    "AP1": (21.31276, -158.08389), "AP3": (21.31281, -158.08163), "AP5": (21.30983, -158.08249),
    "AP4": (21.31141, -158.07947), "AP7": (21.31478, -158.07785), "DH6": (21.31179, -158.08678),
    "DH7": (21.31418, -158.08685), "DH8": (21.31034, -158.08675),
}


def station_xy():
    lat0, lon0 = STATIONS[TARGET]
    xy = {}
    for s, (la, lo) in STATIONS.items():
        xy[s] = ((lo - lon0) * 111320.0 * np.cos(np.radians(lat0)), (la - lat0) * 110540.0)
    return xy


XC_W = 180                 # trailing window (steps) = 30 min
XC_LAGS = np.arange(-24, 49)   # lag k (steps): kt_S(u - k) vs kt_DH9(u); k>0 -> S leads
ADV_MAXLAG = 60            # max history (steps) used for advected values


def _segstart(seg):
    n = len(seg)
    start = np.zeros(n, dtype=np.int64)
    brk = np.r_[True, seg[1:] != seg[:-1]]
    pos = np.where(brk)[0]
    start = pos[np.cumsum(brk) - 1]
    return start


def _rollsum(v, start, w):
    """Trailing sum over [max(t-w+1, segstart), t]; v must have NaN->0 already."""
    c = np.concatenate([[0.0], np.cumsum(v)])
    n = len(v)
    t = np.arange(n)
    lo = np.maximum(t - w + 1, start)
    return c[t + 1] - c[lo]


def _lag_value(a, seg, L):
    """a(t - L) with fractional lag L>=0 (steps), within segment; NaN where unavailable."""
    n = len(a)
    t = np.arange(n)
    ok = np.isfinite(L) & (L >= 0)
    Lc = np.where(ok, L, 0.0)
    i0 = np.floor(Lc).astype(np.int64)
    f = Lc - i0
    j0 = t - i0
    j1 = j0 - 1
    ok &= (j1 >= 0)
    j0c = np.clip(j0, 0, n - 1)
    j1c = np.clip(j1, 0, n - 1)
    ok &= (seg[j0c] == seg) & (seg[j1c] == seg)
    v = a[j0c] * (1 - f) + a[j1c] * f
    # exact integer lag at the segment start (j1 invalid but f==0)
    return np.where(ok, v, np.nan)


def cmv_features(kt: np.ndarray, seg: np.ndarray) -> dict:
    n = len(kt)
    start = _segstart(seg)
    j9 = SENSORS.index(TARGET)
    xy = station_xy()
    d = kt - _gshift(kt, seg, 1)            # first differences (high-pass)
    b0 = d[:, j9]
    feats = {}
    others = [s for s in SENSORS if s != TARGET]
    taus = np.full((n, len(others)), np.nan)
    peaks = np.full((n, len(others)), np.nan)
    for i, s in enumerate(others):
        a0 = d[:, SENSORS.index(s)]
        C = np.full((len(XC_LAGS), n), np.nan)
        for li, k in enumerate(XC_LAGS):
            if k >= 0:
                a = _gshift(a0, seg, k); b = b0
            else:
                a = a0; b = _gshift(b0, seg, -k)
            ok = np.isfinite(a) & np.isfinite(b)
            a = np.where(ok, a, 0.0); b = np.where(ok, b, 0.0)
            nn = _rollsum(ok.astype(np.float64), start, XC_W)
            sa = _rollsum(a, start, XC_W); sb = _rollsum(b, start, XC_W)
            saa = _rollsum(a * a, start, XC_W); sbb = _rollsum(b * b, start, XC_W)
            sab = _rollsum(a * b, start, XC_W)
            with np.errstate(invalid="ignore", divide="ignore"):
                cov = sab - sa * sb / nn
                va = saa - sa * sa / nn
                vb = sbb - sb * sb / nn
                r = cov / np.sqrt(va * vb)
            r[(nn < 30) | ~np.isfinite(r)] = np.nan
            C[li] = r
        Cf = np.where(np.isfinite(C), C, -9.0)
        am = Cf.argmax(0)
        pk = Cf[am, np.arange(n)]
        # parabolic refinement
        amc = np.clip(am, 1, len(XC_LAGS) - 2)
        cm, c0, cp = Cf[amc - 1, np.arange(n)], Cf[amc, np.arange(n)], Cf[amc + 1, np.arange(n)]
        den = cm - 2 * c0 + cp
        with np.errstate(invalid="ignore", divide="ignore"):
            delta = np.where((am == amc) & (den < 0), 0.5 * (cm - cp) / den, 0.0)
        delta = np.clip(delta, -0.5, 0.5)
        tau = XC_LAGS[am] + delta
        valid = pk > -1.5
        taus[:, i] = np.where(valid, tau, np.nan)
        peaks[:, i] = np.where(valid, pk, np.nan)
        feats[f"xtau_{s}"] = taus[:, i]
        feats[f"xpk_{s}"] = peaks[:, i]

    # weighted least squares fit of slowness vector: tau_S*10 = x_S*sx + y_S*sy
    X = np.array([xy[s][0] for s in others]); Y = np.array([xy[s][1] for s in others])
    edge = (taus <= XC_LAGS[0] + 0.5) | (taus >= XC_LAGS[-1] - 0.5)
    w = np.where(np.isfinite(peaks) & ~edge, np.clip(peaks - 0.2, 0, None) ** 2, 0.0)
    T = np.where(w > 0, taus * STEP_S, 0.0)
    sxx = (w * X * X).sum(1); syy = (w * Y * Y).sum(1); sxy = (w * X * Y).sum(1)
    sxt = (w * X * T).sum(1); syt = (w * Y * T).sum(1)
    det = sxx * syy - sxy ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        slx = (syy * sxt - sxy * syt) / det
        sly = (sxx * syt - sxy * sxt) / det
    good = (det > 1e3) & ((w > 0).sum(1) >= 3)
    slx[~good] = np.nan; sly[~good] = np.nan
    s2 = slx ** 2 + sly ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        vx = slx / s2; vy = sly / s2           # velocity of the pattern toward DH9 ... see below
    # tau = r_S . s  > 0 means S sees features before DH9 -> motion is from S to DH9,
    # i.e. velocity points along -r_S direction.  slowness s = -v/|v|^2 => v = -s/|s|^2
    vx, vy = -vx, -vy
    speed = np.sqrt(vx ** 2 + vy ** 2)
    speed = np.where(speed > 40, np.nan, speed)
    feats["cmv_vx"] = vx; feats["cmv_vy"] = vy; feats["cmv_speed"] = speed
    feats["cmv_dir"] = np.arctan2(vy, vx)
    feats["cmv_wsum"] = w.sum(1)
    pred_tau = slx[:, None] * X[None, :] + sly[:, None] * Y[None, :]
    with np.errstate(invalid="ignore"):
        resid = np.sqrt((w * (T - pred_tau) ** 2).sum(1) / w.sum(1))
    feats["cmv_resid"] = np.where(good, resid, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        npk = np.isfinite(peaks).sum(1)
        feats["xpk_mean"] = np.where(npk > 0, np.where(np.isfinite(peaks), peaks, 0).sum(1) / npk, np.nan)

    # advected values: what each upwind sensor saw (tau_S - 60 s) ago
    adv = np.full((n, len(others)), np.nan)
    perp = np.full((n, len(others)), np.nan)
    for i, s in enumerate(others):
        a = kt[:, SENSORS.index(s)]
        L = pred_tau[:, i] / STEP_S - HORIZON
        L = np.where((L >= 0) & (L <= ADV_MAXLAG), L, np.nan)
        adv[:, i] = _lag_value(a, seg, L)
        with np.errstate(invalid="ignore", divide="ignore"):
            perp[:, i] = np.abs(X[i] * vy - Y[i] * vx) / speed
        # pairwise (unfitted) version
        Lp = taus[:, i] - HORIZON
        Lp = np.where((Lp >= 0) & (Lp <= ADV_MAXLAG) & (peaks[:, i] > 0.3), Lp, np.nan)
        feats[f"advp_{s}"] = _lag_value(a, seg, Lp) - kt[:, j9]
        feats[f"adv_{s}"] = adv[:, i] - kt[:, j9]
        feats[f"lead_{s}"] = pred_tau[:, i] / STEP_S - HORIZON
    wa = np.where(np.isfinite(adv), np.exp(-(perp / 150.0) ** 2), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        feats["adv_comb"] = (np.where(np.isfinite(adv), adv, 0) * wa).sum(1) / wa.sum(1) - kt[:, j9]
    feats["adv_wsum"] = wa.sum(1)
    # pairwise-combined (peak-weighted) advected value
    P = np.stack([feats[f"advp_{s}"] for s in others], 1)
    wp = np.where(np.isfinite(P), np.clip(peaks, 0, None) ** 2, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        feats["advp_comb"] = (np.where(np.isfinite(P), P, 0) * wp).sum(1) / wp.sum(1)
    return feats
