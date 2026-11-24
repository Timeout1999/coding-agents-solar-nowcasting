"""
Cloud-advection persistence (reference C, pre-specified in baselines/PRESPEC_strong_references.md).

No training. At each time t, using only rows <= t in the same contiguous 10-s segment:
  1. cross-correlation of 10-s increments of each station with DH9 over the trailing W rows,
     lags m = -30..+30 rows; peak + parabolic refinement -> tau_s (s), rho_s;
  2. QC: rho_s >= 0.3 and peak not at the edge of the lag range;
  3. weighted least squares tau_s = p . r_s (weights rho_s^2, >= 3 stations, speed 1..30 m/s);
  4. advection: stations with lead L_s = p . r_s - 60 s in [0, 300] s contribute kt_s(t - L_s)
     (linear interpolation) with weight exp(-d_perp^2 / (2 sigma^2));
  5. fallback to smart persistence kt_DH9(t) when no vector / no station / total weight < 0.05.
Missing stations are skipped; nothing is imputed.
"""
from pathlib import Path
import numpy as np, pandas as pd

SENSORS = ['DH1', 'DH2', 'DH3', 'DH4', 'DH5', 'DH6', 'DH7', 'DH8', 'DH9', 'DH10', 'DH11',
           'AP1', 'AP3', 'AP4', 'AP5', 'AP6', 'AP7']
TARGET = 'DH9'
STEP, H = 10.0, 60.0
MAXLAG = 30                 # rows, +-300 s
RHO_MIN, MIN_ST = 0.3, 3
VMIN, VMAX = 1.0, 30.0      # m/s
LMAX = 300.0                # s, maximum look-back of an advected value
WMIN = 0.05


def station_xy(stations_csv: Path):
    st = pd.read_csv(stations_csv).set_index('station')
    lat0, lon0 = st.loc[TARGET, 'lat'], st.loc[TARGET, 'lon']
    x = (st.lon - lon0) * 111320.0 * np.cos(np.radians(lat0))
    y = (st.lat - lat0) * 110540.0
    return {s: (float(x[s]), float(y[s])) for s in SENSORS}


def _segments(index):
    t = pd.DatetimeIndex(pd.to_datetime(index)).to_numpy().astype('datetime64[s]').astype(np.int64)
    new = np.r_[True, np.diff(t) != int(STEP)]
    seg = np.cumsum(new)
    start = np.maximum.accumulate(np.where(new, np.arange(len(t)), 0))
    return seg, start


def _shift(x, k, start):
    """x[i-k] if i-k lies in the same segment, else NaN (k >= 0)."""
    n = len(x); out = np.full(n, np.nan)
    if k == 0:
        return x.astype(float).copy()
    i = np.arange(n); j = i - k
    ok = j >= start
    out[ok] = x[j[ok]]
    return out


def _rollsum(v, start, w):
    c = np.r_[0.0, np.cumsum(v)]
    i = np.arange(len(v))
    lo = np.maximum(i - w + 1, start)
    return c[i + 1] - c[lo]


def _rolling_corr(a, b, start, w):
    ok = np.isfinite(a) & np.isfinite(b)
    a = np.where(ok, a, 0.0); b = np.where(ok, b, 0.0)
    n = _rollsum(ok.astype(float), start, w)
    sa, sb = _rollsum(a, start, w), _rollsum(b, start, w)
    saa, sbb, sab = _rollsum(a * a, start, w), _rollsum(b * b, start, w), _rollsum(a * b, start, w)
    with np.errstate(invalid='ignore', divide='ignore'):
        cov = sab - sa * sb / n
        va, vb = saa - sa * sa / n, sbb - sb * sb / n
        r = cov / np.sqrt(va * vb)
    r[(n < w / 3) | ~np.isfinite(r)] = np.nan
    return r


def forecast(df: pd.DataFrame, xy: dict, W: int, sigma: float, return_diag=False):
    """kt_DH9(t+60) forecast for every row of df (rows sorted by time)."""
    n = len(df)
    seg, start = _segments(df.index)
    K = {s: df[f'kt_{s}'].to_numpy(dtype=float) for s in SENSORS}
    dk = {s: K[s] - _shift(K[s], 1, start) for s in SENSORS}
    others = [s for s in SENSORS if s != TARGET]
    lags = np.arange(-MAXLAG, MAXLAG + 1)
    b0 = dk[TARGET]
    TAU = np.full((n, len(others)), np.nan); RHO = np.full((n, len(others)), np.nan)
    rows = np.arange(n)
    for k, s in enumerate(others):
        C = np.empty((len(lags), n))
        for li, m in enumerate(lags):
            if m >= 0:
                a, b = _shift(dk[s], m, start), b0
            else:
                a, b = dk[s], _shift(b0, -m, start)
            C[li] = _rolling_corr(a, b, start, W)
        Cf = np.where(np.isfinite(C), C, -np.inf)
        best = Cf.argmax(0)
        c0 = Cf[best, rows]
        inner = (best > 0) & (best < len(lags) - 1) & np.isfinite(c0)
        bm, bp = np.clip(best - 1, 0, len(lags) - 1), np.clip(best + 1, 0, len(lags) - 1)
        cm, cp = C[bm, rows], C[bp, rows]
        den = cm - 2 * c0 + cp
        with np.errstate(invalid='ignore', divide='ignore'):
            d = np.where(inner & (den < 0), 0.5 * (cm - cp) / den, 0.0)
        d = np.clip(np.nan_to_num(d), -0.5, 0.5)
        good = inner & (c0 >= RHO_MIN)
        TAU[:, k] = np.where(good, (lags[best] + d) * STEP, np.nan)
        RHO[:, k] = np.where(good, c0, np.nan)

    R = np.array([xy[s] for s in others])
    rx, ry = R[:, 0], R[:, 1]
    Wt = np.where(np.isfinite(TAU), RHO ** 2, 0.0)
    T = np.nan_to_num(TAU)
    Sxx, Syy, Sxy = (Wt * rx * rx).sum(1), (Wt * ry * ry).sum(1), (Wt * rx * ry).sum(1)
    Bx, By = (Wt * rx * T).sum(1), (Wt * ry * T).sum(1)
    det = Sxx * Syy - Sxy ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        px = (Syy * Bx - Sxy * By) / det
        py = (Sxx * By - Sxy * Bx) / det
        p2 = px ** 2 + py ** 2
        vx, vy = -px / p2, -py / p2
    speed = np.sqrt(vx ** 2 + vy ** 2)
    has_v = ((Wt > 0).sum(1) >= MIN_ST) & (det > 0) & np.isfinite(speed) & (speed >= VMIN) & (speed <= VMAX)

    num = np.zeros(n); den = np.zeros(n)
    for k, s in enumerate(others):
        lead = px * rx[k] + py * ry[k]               # s sees a pattern `lead` seconds before DH9
        L = lead - H                                   # how long ago s saw the air reaching DH9 at t+60
        q = L / STEP
        okq = has_v & np.isfinite(q) & (L >= 0) & (L <= LMAX)
        q = np.where(okq, q, 0.0)
        i0 = np.floor(q).astype(int); f = q - i0
        j0, j1 = rows - i0, rows - i0 - 1
        x = K[s]
        v0 = np.where(j0 >= start, x[np.clip(j0, 0, n - 1)], np.nan)
        v1 = np.where(j1 >= start, x[np.clip(j1, 0, n - 1)], np.nan)
        val = np.where(f == 0, v0, (1 - f) * v0 + f * v1)
        with np.errstate(invalid='ignore', divide='ignore'):
            dperp = np.abs(rx[k] * vy - ry[k] * vx) / speed
        w = np.exp(-dperp ** 2 / (2 * sigma ** 2))
        use = okq & np.isfinite(val) & np.isfinite(w)
        num += np.where(use, w * val, 0.0); den += np.where(use, w, 0.0)
    k9 = K[TARGET]
    adv = np.where(den >= WMIN, num / np.maximum(den, 1e-12), np.nan)
    out = np.where(np.isfinite(adv), adv, k9)
    out = np.clip(out, 0.0, 2.0)
    if return_diag:
        return out, dict(has_vector=has_v, advected=np.isfinite(adv), speed=np.where(has_v, speed, np.nan),
                         direction_from_deg=np.where(has_v, (np.degrees(np.arctan2(-vx, -vy)) + 360) % 360, np.nan))
    return out
