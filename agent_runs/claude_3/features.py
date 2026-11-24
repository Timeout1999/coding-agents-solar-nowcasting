"""Feature engineering shared by train.py and predict.py.

All features for row t use only rows with time <= t (causal shifts / trailing windows
inside contiguous 10-s segments).
"""
import numpy as np
import pandas as pd

TARGET = "DH9"
SENSORS = ["DH1", "DH2", "DH3", "DH4", "DH5", "DH6", "DH7", "DH8", "DH9", "DH10", "DH11",
           "AP1", "AP3", "AP4", "AP5", "AP6", "AP7"]
STEP_S = 10
HORIZON = 6  # 6 x 10 s = 60 s

# sensors east (upwind under trade winds) of DH9, used for cross-correlation wind proxies
UPWIND_PAIRS = [("AP7", "AP3"), ("AP3", "DH5"), ("AP4", "AP1"), ("AP3", "DH9"), ("AP1", "DH9")]
XCORR_LAGS = list(range(0, 13))
XCORR_WIN = 60  # 10 minutes


def station_xy(stations: pd.DataFrame) -> pd.DataFrame:
    st = stations.set_index("station")
    lat0, lon0 = st.loc[TARGET, "lat"], st.loc[TARGET, "lon"]
    out = pd.DataFrame(index=st.index)
    out["x"] = (st["lon"] - lon0) * 111320.0 * np.cos(np.radians(lat0))  # east (m)
    out["y"] = (st["lat"] - lat0) * 110540.0  # north (m)
    return out


def segment_ids(index: pd.DatetimeIndex) -> np.ndarray:
    t = pd.Series(index.values)
    gap = t.diff().dt.total_seconds().ne(STEP_S)
    return gap.cumsum().to_numpy()


def _shift(a: np.ndarray, k: int, seg: np.ndarray) -> np.ndarray:
    """Shift 1-d/2-d array forward by k rows (value from t-k), NaN across segment starts."""
    out = np.full_like(a, np.nan, dtype=np.float64)
    if k == 0:
        return a.astype(np.float64).copy()
    if k > 0:
        out[k:] = a[:-k]
        bad = np.zeros(len(seg), dtype=bool)
        bad[:k] = True
        bad[k:] |= seg[k:] != seg[:-k]
    else:
        out[:k] = a[-k:]
        bad = np.zeros(len(seg), dtype=bool)
        bad[k:] = True
        bad[:k] |= seg[:k] != seg[-k:]
    out[bad] = np.nan
    return out


def _roll(s: pd.Series, seg: np.ndarray, win: int, fn: str) -> np.ndarray:
    g = s.groupby(seg)
    r = g.rolling(win, min_periods=max(2, win // 3))
    r = getattr(r, fn)()
    return r.reset_index(level=0, drop=True).to_numpy()


def build_features(df: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_index() if not df.index.is_monotonic_increasing else df
    seg = segment_ids(df.index)
    n = len(df)
    kt = {s: df[f"kt_{s}"].to_numpy(dtype=np.float64) for s in SENSORS}
    k0 = kt[TARGET]
    F = {}

    # --- solar geometry / time ---
    F["zenith"] = df["zenith"].to_numpy()
    F["ghi_cs"] = df["ghi_cs"].to_numpy()
    tod = (df.index.hour * 3600 + df.index.minute * 60 + df.index.second).to_numpy()
    F["tod"] = tod / 3600.0
    F["kt_now"] = k0
    F["ghi_now"] = k0 * F["ghi_cs"]

    # --- target sensor history ---
    for L in [1, 2, 3, 4, 5, 6, 8, 10, 12, 18, 24, 36]:
        F[f"d_{TARGET}_l{L}"] = k0 - _shift(k0, L, seg)

    s0 = pd.Series(k0)
    for w in [6, 18, 60, 180]:
        F[f"{TARGET}_mean{w}"] = _roll(s0, seg, w, "mean") - k0
        F[f"{TARGET}_std{w}"] = _roll(s0, seg, w, "std")
        F[f"{TARGET}_max{w}"] = _roll(s0, seg, w, "max") - k0
        F[f"{TARGET}_min{w}"] = _roll(s0, seg, w, "min") - k0
    dk = pd.Series(np.abs(np.diff(k0, prepend=np.nan)))
    dk[pd.Series(seg).diff().ne(0).to_numpy()] = np.nan
    for w in [18, 60]:
        F[f"{TARGET}_var{w}"] = _roll(dk, seg, w, "mean")

    # --- network sensors: relative levels and lags ---
    others = [s for s in SENSORS if s != TARGET]
    for s in others:
        ks = kt[s]
        for L in range(0, 13):
            F[f"r_{s}_l{L}"] = _shift(ks, L, seg) - k0
        for L in [15, 18]:
            F[f"r_{s}_l{L}"] = _shift(ks, L, seg) - k0
        F[f"{s}_d1"] = ks - _shift(ks, 1, seg)
        F[f"{s}_d3"] = ks - _shift(ks, 3, seg)

    K = np.column_stack([kt[s] for s in SENSORS])
    F["net_mean"] = K.mean(1) - k0
    F["net_std"] = K.std(1)
    F["net_min"] = K.min(1) - k0
    F["net_max"] = K.max(1) - k0
    xy = station_xy(stations).loc[SENSORS]
    east = xy["x"].to_numpy() > 300
    F["east_mean"] = K[:, east].mean(1) - k0
    F["east_std"] = K[:, east].std(1)
    nm = pd.Series(K.mean(1))
    for w in [18, 60, 180]:
        F[f"net_mean{w}"] = _roll(nm, seg, w, "mean") - k0
        F[f"net_std{w}"] = _roll(nm, seg, w, "std")

    # spatial gradient of kt (least-squares plane fit across the network)
    X = np.column_stack([np.ones(len(SENSORS)), xy["x"].to_numpy() / 1000, xy["y"].to_numpy() / 1000])
    P = np.linalg.pinv(X)  # 3 x 17
    coef = K @ P.T
    F["grad_x"] = coef[:, 1]
    F["grad_y"] = coef[:, 2]
    D = np.vstack([np.zeros((1, K.shape[1])), np.diff(K, axis=0)])
    D[np.r_[True, seg[1:] != seg[:-1]]] = np.nan
    cd = D @ P.T  # gradient of temporal change
    F["dgrad_x"] = cd[:, 1]
    F["dgrad_y"] = cd[:, 2]

    # --- cloud-motion proxies: trailing cross-correlation of 10-s increments ---
    dser = {s: pd.Series(_shift(kt[s], 0, seg) - _shift(kt[s], 1, seg)) for s in SENSORS}
    for a, b in UPWIND_PAIRS:
        cors = []
        for L in XCORR_LAGS:
            xa = _shift(dser[a].to_numpy(), L, seg)
            c = _rolling_corr(xa, dser[b].to_numpy(), seg, XCORR_WIN)
            cors.append(c)
        C = np.column_stack(cors)
        Cf = np.where(np.isnan(C), -np.inf, C)
        best = np.argmax(Cf, axis=1).astype(float)
        best[np.all(np.isnan(C), axis=1)] = np.nan
        F[f"xc_{a}_{b}_lag"] = best
        F[f"xc_{a}_{b}_max"] = np.nanmax(np.where(np.isnan(C), -2, C), axis=1)
        F[f"xc_{a}_{b}_l0"] = C[:, 0]

    # --- frozen-cloud advection forecasts with trailing velocity selection ---
    F.update(advection_features(K, k0, seg, xy[["x", "y"]].to_numpy()))

    out = pd.DataFrame(F, index=df.index)
    return out.astype(np.float32)


ADV_SPEEDS = np.arange(3.0, 17.0, 1.0)      # cloud speed candidates (m/s)
ADV_DIRS = np.arange(20.0, 141.0, 10.0)     # direction clouds come FROM (deg from north)
ADV_SIGMA = 150.0                           # cross-wind kernel width (m)
ADV_MAXL = 30                               # max look-back (10-s steps)


def _advect(SH, P, horizon_s, sigma=ADV_SIGMA):
    """Advection forecasts of the target for all velocity candidates. Returns (C, n)."""
    n = SH.shape[1]
    out = np.empty((len(ADV_SPEEDS) * len(ADV_DIRS), n), dtype=np.float64)
    j = 0
    for sp in ADV_SPEEDS:
        for d in ADV_DIRS:
            u = np.array([np.sin(np.radians(d)), np.cos(np.radians(d))])  # points upwind
            along = P @ u
            perp = P @ np.array([-u[1], u[0]])
            tau = along / sp - horizon_s  # how long ago sensor saw the air reaching target at t+h
            w = np.exp(-perp ** 2 / (2 * sigma ** 2)) * np.where(tau >= 0, 1.0, np.exp(tau / 20.0))
            w[tau / STEP_S > ADV_MAXL] = 0.0
            num = np.zeros(n)
            den = np.zeros(n)
            for i in np.flatnonzero(w > 0.02):
                q = max(tau[i], 0.0) / STEP_S
                l0 = int(q)
                f = q - l0
                l1 = min(l0 + 1, ADV_MAXL)
                v = (1 - f) * SH[l0, :, i] + f * SH[l1, :, i]
                good = ~np.isnan(v)
                num += w[i] * np.where(good, v, 0.0)
                den += w[i] * good
            out[j] = np.where(den > 0.05, num / np.maximum(den, 1e-9), np.nan)
            j += 1
    return out


def _seg_rolling_nanmean(E, seg, win, minp=10):
    m = ~np.isnan(E)
    s = _seg_rolling_sum(np.where(m, E, 0.0), seg, win)
    c = _seg_rolling_sum(m.astype(np.float64), seg, win)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = s / c
    r[c < minp] = np.nan
    return r


def advection_features(K, k0, seg, P):
    F = {}
    SH = np.stack([_shift(K, L, seg) for L in range(ADV_MAXL + 1)])  # (L, n, S)
    cand = np.array([(sp, d) for sp in ADV_SPEEDS for d in ADV_DIRS])
    A60 = _advect(SH, P, 60.0).T  # (n, C)
    n = len(k0)
    rows = np.arange(n)
    # error of the forecast issued 60 s ago, verified now
    E = (_shift(A60, HORIZON, seg) - k0[:, None]) ** 2
    pers_e = (k0 - _shift(k0, HORIZON, seg)) ** 2
    best_by_w = {}
    for W in [90, 360, 720]:
        R = _seg_rolling_nanmean(E, seg, W)
        bad = np.all(np.isnan(R), axis=1)
        Rf = np.where(np.isnan(R), np.inf, R)
        b = np.argmin(Rf, axis=1)
        best_by_w[W] = (b, bad)
        pb = A60[rows, b]
        F[f"adv_best{W}"] = np.where(bad, np.nan, pb - k0)
        F[f"adv_sp{W}"] = np.where(bad, np.nan, cand[b, 0])
        F[f"adv_dir{W}"] = np.where(bad, np.nan, cand[b, 1])
        mn = np.where(bad, np.nan, Rf[rows, b])
        F[f"adv_err{W}"] = np.sqrt(mn)
        F[f"pers_err{W}"] = np.sqrt(_seg_rolling_nanmean(pers_e[:, None], seg, W)[:, 0])
        if W in (90, 360):
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                wts = np.exp(-(R / mn[:, None] - 1.0) * 5.0)
            wts = np.where(np.isnan(wts) | np.isnan(A60), 0.0, wts)
            sw = wts.sum(1)
            soft = (wts * np.nan_to_num(A60)).sum(1) / np.maximum(sw, 1e-12)
            F[f"adv_soft{W}"] = np.where(bad | (sw <= 0), np.nan, soft - k0)
    i_fix = int(np.flatnonzero((cand[:, 0] == 9.0) & (cand[:, 1] == 60.0))[0])
    F["adv_fix"] = A60[:, i_fix] - k0
    del E
    # same velocity (W=360 choice) at neighbouring horizons, and a wider cross-wind kernel
    b, bad = best_by_w[360]
    for h in (30.0, 90.0):
        Ah = _advect(SH, P, h)
        F[f"adv_h{int(h)}"] = np.where(bad, np.nan, Ah[b, rows] - k0)
    Aw = _advect(SH, P, 60.0, sigma=350.0)
    F["adv_wide"] = np.where(bad, np.nan, Aw[b, rows] - k0)
    return F


def _seg_rolling_sum(x: np.ndarray, seg: np.ndarray, win: int) -> np.ndarray:
    """Trailing rolling sum of x (no NaNs) over `win` rows, restarted at segment starts."""
    x = np.asarray(x, dtype=np.float64)
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])
    idx = np.arange(len(x))
    starts = np.r_[0, np.flatnonzero(seg[1:] != seg[:-1]) + 1]
    seg_start = starts[np.searchsorted(starts, idx, side="right") - 1]
    lo = np.maximum(idx - win + 1, seg_start)
    return c[idx + 1] - c[lo]


def _rolling_corr(a: np.ndarray, b: np.ndarray, seg: np.ndarray, win: int, minp: int = 20) -> np.ndarray:
    """Trailing rolling Pearson correlation within segments, ignoring NaN pairs."""
    m = ~(np.isnan(a) | np.isnan(b))
    a0 = np.where(m, a, 0.0)
    b0 = np.where(m, b, 0.0)
    n = _seg_rolling_sum(m.astype(float), seg, win)
    sa = _seg_rolling_sum(a0, seg, win)
    sb = _seg_rolling_sum(b0, seg, win)
    sab = _seg_rolling_sum(a0 * b0, seg, win)
    saa = _seg_rolling_sum(a0 * a0, seg, win)
    sbb = _seg_rolling_sum(b0 * b0, seg, win)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sab - sa * sb / n
        va = saa - sa * sa / n
        vb = sbb - sb * sb / n
        r = cov / np.sqrt(va * vb)
    r[(n < minp) | (va <= 1e-12) | (vb <= 1e-12)] = np.nan
    return r


def make_target(df: pd.DataFrame):
    """Return (delta kt target at t+60 s, clear-sky GHI at t+60 s); NaN where unavailable."""
    seg = segment_ids(df.index)
    k0 = df[f"kt_{TARGET}"].to_numpy(dtype=np.float64)
    kf = _shift(k0, -HORIZON, seg)
    csf = _shift(df["ghi_cs"].to_numpy(dtype=np.float64), -HORIZON, seg)
    return kf - k0, csf
