"""Diagnostics of the cloud-advection persistence on the hidden test month (quoted in Section 2.4 and discussed in the
reply on availability): share of scored rows with a cloud-motion vector and with an advected forecast, median speed and
direction, and why the vector or the advected forecast is missing.
    python src/advection_diagnostics.py   -> results/advection_diagnostics.json
Needs private/test.csv (rebuilt by src/build_dataset.py) and baselines/advection/{config.json, eval/predictions.csv}."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'baselines' / 'advection'))
import advection_core as ac

cfg = json.loads((ROOT / 'baselines/advection/config.json').read_text())
df = pd.read_csv(ROOT / 'private/test.csv', index_col=0, parse_dates=[0]).sort_index()
xy = ac.station_xy(ROOT / 'agent_task/data/stations.csv')
_, d = ac.forecast(df, xy, cfg['W'], cfg['sigma'], return_diag=True)
ev = pd.read_csv(ROOT / 'baselines/advection/eval/predictions.csv').eval_row.astype(bool).to_numpy()

t = df.index
day_start = pd.Series(t).groupby(t.date).transform('min').to_numpy()
first30 = (t - day_start) < pd.Timedelta(minutes=30)                  # correlation window not yet filled
var = pd.Series(df.kt_DH9.to_numpy()).diff().abs().rolling(180, min_periods=30).mean().to_numpy()
calm = var < np.nanquantile(var[ev], 0.25)                           # lowest-quartile variability of DH9

hv, adv, sp, dr = d['has_vector'], d['advected'], d['speed'], d['direction_from_deg']
nv, va, ad = ev & ~hv, ev & hv & ~adv, ev & adv
q = lambda x: [round(float(v), 1) for v in np.nanquantile(x, [.25, .5, .75])]
out = dict(
    W_rows=cfg['W'], sigma_m=cfg['sigma'], n_scored=int(ev.sum()),
    frac_vector=round(float(hv[ev].mean()), 4), frac_advected=round(float(adv[ev].mean()), 4),
    median_speed_ms=round(float(np.nanmedian(sp[ev])), 2), median_dir_from_deg=round(float(np.nanmedian(dr[ev])), 1),
    no_vector=dict(frac_of_scored=round(float(nv.sum() / ev.sum()), 4),
                   share_first_30min_of_day=round(float((nv & first30).sum() / nv.sum()), 3),
                   share_calm_not_first_30min=round(float((nv & ~first30 & calm).sum() / nv.sum()), 3)),
    vector_but_not_advected=dict(frac_of_scored=round(float(va.sum() / ev.sum()), 4),
                                 speed_q25_50_75=q(sp[va]), dir_from_q25_50_75=q(dr[va])),
    advected=dict(speed_q25_50_75=q(sp[ad]), dir_from_q25_50_75=q(dr[ad])))
(ROOT / 'results/advection_diagnostics.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
