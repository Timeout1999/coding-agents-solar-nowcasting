"""60-s-ahead forecast of kt_DH9 using the Kalaeloa pyranometer network.

predict(df) -> np.ndarray of kt_DH9(t+60s) forecasts, one per row of df.
All features are strictly causal (only rows with time <= t are used).
"""
import os
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SENSORS = ["DH1", "DH2", "DH3", "DH4", "DH5", "DH6", "DH7", "DH8", "DH9", "DH10",
           "DH11", "AP1", "AP3", "AP4", "AP5", "AP6", "AP7"]
TARGET = "DH9"
STEP = 10            # seconds per row
H = 6                # horizon in rows (60 s)
MAXLAG = 18          # max advection lag searched (rows, 180 s)
CORR_WIN = 180       # rows (30 min) for the rolling lag-correlation
KT_CLIP = (0.0, 2.0)

# station coordinates (from data/stations.csv), converted to local metres east/north of DH9
_STATIONS = {
    "DH3": (21.31236, -158.08463), "DH4": (21.31303, -158.08505), "DH5": (21.31357, -158.08424),
    "DH10": (21.31183, -158.08554), "DH11": (21.31042, -158.08530), "DH9": (21.31268, -158.08688),
    "DH2": (21.31451, -158.08534), "DH1": (21.31533, -158.08700), "AP6": (21.30812, -158.07935),
    "AP1": (21.31276, -158.08389), "AP3": (21.31281, -158.08163), "AP5": (21.30983, -158.08249),
    "AP4": (21.31141, -158.07947), "AP7": (21.31478, -158.07785), "DH6": (21.31179, -158.08678),
    "DH7": (21.31418, -158.08685), "DH8": (21.31034, -158.08675),
}
_lat0, _lon0 = _STATIONS[TARGET]
STATION_XY = {s: ((lo - _lon0) * 111320.0 * np.cos(np.radians(_lat0)), (la - _lat0) * 110540.0)
              for s, (la, lo) in _STATIONS.items()}


def _regularize(df):
    """Put df on a regular 10-s grid (gaps -> NaN rows). Returns grid df."""
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq=f"{STEP}s")
    return df.reindex(full)


def build_features(df):
    """Return (features DataFrame on original rows, grid helpers).

    df: original-format dataframe indexed by time_hst.
    """
    orig_index = pd.to_datetime(df.index)
    g = _regularize(df)
    kt = pd.DataFrame({s: g[f"kt_{s}"].clip(*KT_CLIP) for s in SENSORS}, index=g.index)
    F = {}
    y0 = kt[TARGET]

    # --- deterministic / solar
    F["zenith"] = g["zenith"]
    F["ghi_cs"] = g["ghi_cs"]
    # clear-sky change over the horizon (zenith known at t, extrapolate linearly)
    F["dzen"] = g["zenith"] - g["zenith"].shift(1)
    F["hour"] = g.index.hour + g.index.minute / 60.0

    # --- target sensor history
    for l in [0, 1, 2, 3, 4, 5, 6, 9, 12, 18, 30]:
        F[f"t_lag{l}"] = y0.shift(l)
    for w in [3, 6, 12, 30, 60, 180]:
        r = y0.rolling(w, min_periods=max(1, w // 2))
        F[f"t_mean{w}"] = r.mean() - y0
        F[f"t_std{w}"] = r.std()
        F[f"t_max{w}"] = r.max() - y0
        F[f"t_min{w}"] = r.min() - y0
    F["t_d1"] = y0 - y0.shift(1)
    F["t_d3"] = y0 - y0.shift(3)
    F["t_d6"] = y0 - y0.shift(6)

    # --- network: current values and short lags, relative to target
    for s in SENSORS:
        if s == TARGET:
            continue
        x = kt[s]
        for l in [0, 1, 2, 3, 6]:
            F[f"{s}_l{l}"] = x.shift(l) - y0
        F[f"{s}_d3"] = x - x.shift(3)
        F[f"{s}_d6"] = x - x.shift(6)
        F[f"{s}_std12"] = x.rolling(12, min_periods=6).std()

    # network aggregates
    allkt = kt.values
    F["net_mean"] = pd.Series(np.nanmean(allkt, axis=1), index=g.index) - y0
    F["net_std"] = pd.Series(np.nanstd(allkt, axis=1), index=g.index)
    F["net_min"] = pd.Series(np.nanmin(allkt, axis=1), index=g.index) - y0
    F["net_max"] = pd.Series(np.nanmax(allkt, axis=1), index=g.index) - y0
    F["net_mean_std180"] = kt.mean(axis=1).rolling(180, min_periods=30).std()

    # --- advection: rolling lagged correlation between increments of sensor s and
    #     increments of the target (only past data). Positive lag = s is upwind.
    dy = y0.diff()
    n = len(g)
    lags = np.arange(-MAXLAG, MAXLAG + 1)
    others = [s for s in SENSORS if s != TARGET]
    TAU = np.full((n, len(others)), np.nan)
    RHO = np.full((n, len(others)), np.nan)
    rows = np.arange(n)
    for k, s in enumerate(others):
        dx = kt[s].diff()
        C = np.full((n, len(lags)), np.nan)
        for j, l in enumerate(lags):
            a, b = max(l, 0), max(-l, 0)
            C[:, j] = dx.shift(a).rolling(CORR_WIN, min_periods=60).corr(dy.shift(b)).values
        Cf = np.where(np.isfinite(C), C, -np.inf)
        best = np.argmax(Cf, axis=1)
        c0 = Cf[rows, best]
        good = np.isfinite(c0)
        # parabolic sub-step refinement
        bm = np.clip(best - 1, 0, len(lags) - 1)
        bp = np.clip(best + 1, 0, len(lags) - 1)
        cm, cp = C[rows, bm], C[rows, bp]
        den = cm - 2 * c0 + cp
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where((best > 0) & (best < len(lags) - 1) & np.isfinite(den) & (den < 0),
                            0.5 * (cm - cp) / den, 0.0)
        frac = np.clip(np.nan_to_num(frac), -0.5, 0.5)
        tau = (lags[best] + frac) * STEP
        tau[~good] = np.nan
        c0 = np.where(good, c0, np.nan)
        TAU[:, k] = tau
        RHO[:, k] = c0
        F[f"{s}_tau"] = tau
        F[f"{s}_rho"] = c0

    # per-sensor advected values (integer-step tau, available only if tau >= H)
    xvs = {s: kt[s].values for s in others}

    def sample(xv, back_rows):
        """value of xv at (row - back_rows), linear interpolation, NaN if invalid."""
        ok = np.isfinite(back_rows) & (back_rows >= 0)
        br = np.where(ok, back_rows, 0.0)
        pos = rows - br
        i0 = np.floor(pos).astype(int)
        fr = pos - i0
        ok &= i0 >= 0
        i0c = np.clip(i0, 0, n - 1)
        i1c = np.clip(i0 + 1, 0, n - 1)
        v = xv[i0c] * (1 - fr) + xv[i1c] * fr
        v = np.where(fr == 0, xv[i0c], v)
        return np.where(ok, v, np.nan)

    adv_num = np.zeros(n); adv_den = np.zeros(n)
    for k, s in enumerate(others):
        back = TAU[:, k] / STEP - H
        v1 = sample(xvs[s], back)
        v0 = sample(xvs[s], back + H)
        F[f"{s}_adv"] = v1 - y0.values
        F[f"{s}_advd"] = v1 - v0
        w = np.nan_to_num(np.clip(RHO[:, k], 0, None)) * np.isfinite(v1 - v0)
        adv_num += np.nan_to_num(v1 - v0) * w
        adv_den += w
    F["adv_comb"] = np.where(adv_den > 0, adv_num / np.maximum(adv_den, 1e-9), np.nan)
    F["adv_wsum"] = adv_den

    # --- global slowness vector p (s/m) by weighted LS: tau_s = p . r_s
    st = pd.read_csv(os.path.join(HERE, "data", "stations.csv")).set_index("station") \
        if os.path.exists(os.path.join(HERE, "data", "stations.csv")) else None
    R = np.array([STATION_XY[s] for s in others])  # (m) relative to target
    W = np.clip(RHO - 0.2, 0, None) ** 2
    W = np.where(np.isfinite(TAU) & (np.abs(TAU) < MAXLAG * STEP - 5), W, 0.0)
    W = np.nan_to_num(W)
    T = np.nan_to_num(TAU)
    rx, ry = R[:, 0], R[:, 1]
    ridge = 1e-3
    Sxx = (W * rx * rx).sum(1) + ridge * 1e4
    Syy = (W * ry * ry).sum(1) + ridge * 1e4
    Sxy = (W * rx * ry).sum(1)
    Bx = (W * rx * T).sum(1)
    By = (W * ry * T).sum(1)
    det = Sxx * Syy - Sxy ** 2
    px = (Syy * Bx - Sxy * By) / det
    py = (Sxx * By - Sxy * Bx) / det
    nw = (W > 0).sum(1)
    bad = nw < 3
    px[bad] = np.nan; py[bad] = np.nan
    p2 = px ** 2 + py ** 2
    vx, vy = px / p2, py / p2          # cloud velocity is opposite of the "upwind" direction
    # with tau_s = p.r_s > 0 for upwind sensors, velocity points from upwind to target: -p/|p|^2
    vx, vy = -vx, -vy
    speed = np.sqrt(vx ** 2 + vy ** 2)
    speed = np.where(speed > 40, np.nan, speed)
    F["p_x"] = px; F["p_y"] = py
    F["v_speed"] = speed
    F["v_dir"] = np.arctan2(vy, vx)
    F["p_nw"] = nw
    F["p_wsum"] = W.sum(1)
    pred_tau = px[:, None] * rx[None, :] + py[:, None] * ry[None, :]
    resid = np.sqrt((W * (T - pred_tau) ** 2).sum(1) / np.maximum(W.sum(1), 1e-9))
    F["p_resid"] = np.where(bad, np.nan, resid)

    # arrival-based features per sensor using the global vector
    num = np.zeros(n); den = np.zeros(n); numd = np.zeros(n)
    for k, s in enumerate(others):
        arr = pred_tau[:, k]                              # s (seconds upwind)
        # cross-wind distance
        ex, ey = rx[k] + arr * vx, ry[k] + arr * vy       # r_s - (upwind point at arr)
        perp = np.sqrt(ex ** 2 + ey ** 2)
        F[f"{s}_arr"] = arr
        F[f"{s}_perp"] = perp
        back = arr / STEP - H
        v1 = sample(xvs[s], back)
        v0 = sample(xvs[s], back + H)
        F[f"{s}_gadv"] = v1 - y0.values
        w = np.exp(-(perp / 150.0) ** 2) * np.isfinite(v1 - v0) * (arr < 400)
        w = np.nan_to_num(w)
        num += np.nan_to_num(v1) * w
        numd += np.nan_to_num(v1 - v0) * w
        den += w
    F["gadv_val"] = np.where(den > 0.05, num / np.maximum(den, 1e-9), np.nan) - y0.values
    F["gadv_d"] = np.where(den > 0.05, numd / np.maximum(den, 1e-9), np.nan)
    F["gadv_wsum"] = den

    # spatial-kernel estimate of current kt at the point that will be over the target in h s
    allx = np.array([STATION_XY[s] for s in SENSORS])
    KT = kt.values
    def upwind_estimate(hs, sig, delay=0):
        """kernel estimate of kt at time t-delay at the point that reaches the target at t+hs."""
        dist = hs + delay
        ux, uy = -vx * dist, -vy * dist
        d2 = (allx[None, :, 0] - ux[:, None]) ** 2 + (allx[None, :, 1] - uy[:, None]) ** 2
        KTd = KT if delay == 0 else np.vstack([np.full((delay // STEP, KT.shape[1]), np.nan),
                                               KT[:n - delay // STEP]])
        wk = np.nan_to_num(np.exp(-d2 / (2 * sig ** 2)) * np.isfinite(KTd))
        sw = wk.sum(1)
        est = (np.nan_to_num(KTd) * wk).sum(1) / np.maximum(sw, 1e-9)
        return np.where(sw > 0.05, est, np.nan), sw, d2

    for hs in [30, 60, 90]:
        est, sw, d2 = upwind_estimate(hs, 120.0)
        F[f"up{hs}"] = est - y0.values
        F[f"up{hs}_w"] = sw
        F[f"up{hs}_dmin"] = np.sqrt(np.min(np.where(np.isfinite(d2), d2, np.inf), axis=1))

    X = pd.DataFrame({k: np.asarray(v) for k, v in F.items()}, index=g.index)
    X = X.reindex(orig_index)
    return X.astype(np.float32)


def load_models():
    import lightgbm as lgb
    with open(os.path.join(HERE, "model_meta.json")) as f:
        meta = json.load(f)
    boosters = [lgb.Booster(model_file=os.path.join(HERE, fn)) for fn in meta["model_files"]]
    return boosters, meta


def predict(df: pd.DataFrame) -> np.ndarray:
    if "time_hst" in df.columns:
        df = df.set_index("time_hst")
    boosters, meta = load_models()
    X = build_features(df)[meta["features"]]
    pred_delta = np.mean([b.predict(X.values) for b in boosters], axis=0)
    kt0 = pd.to_numeric(df[f"kt_{TARGET}"], errors="coerce").clip(*KT_CLIP).values
    out = kt0 + pred_delta
    out = np.where(np.isfinite(out), out, kt0)
    out = np.where(np.isfinite(out), out, 1.0)
    return np.clip(out, *KT_CLIP).astype(float)
