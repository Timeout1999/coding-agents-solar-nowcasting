"""
Choose W and sigma of the advection reference on the validation block 2010-08-22..08-31 only
(grid fixed in baselines/PRESPEC_strong_references.md). Forecasts are computed on the whole training file
so that the trailing windows are warm; only the validation rows are scored.
    python baselines/advection/select.py  -> baselines/advection/config.json, selection.csv
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from advection_core import forecast, station_xy
from evaluate import make_truth

df = pd.read_csv(ROOT / 'agent_task/data/train.csv', index_col='time_hst', parse_dates=True).sort_index()
xy = station_xy(ROOT / 'agent_task/data/stations.csv')
y, cs = make_truth(df)
val = (df.index >= '2010-08-22') & np.isfinite(y)
sp = df['kt_DH9'].to_numpy()
rmse_sp = float(np.sqrt(np.mean(((sp - y) * cs)[val] ** 2)))
rows = []
for W in (60, 180):
    for sigma in (75.0, 150.0, 300.0):
        yhat, diag = forecast(df, xy, W, sigma, return_diag=True)
        r = float(np.sqrt(np.mean(((yhat - y) * cs)[val] ** 2)))
        rows.append(dict(W=W, sigma=sigma, RMSE_GHI=r, skill_vs_SP=1 - r / rmse_sp,
                         frac_vector=float(diag['has_vector'][val].mean()),
                         frac_advected=float(diag['advected'][val].mean()),
                         median_speed=float(np.nanmedian(diag['speed'][val])),
                         median_dir_from=float(np.nanmedian(diag['direction_from_deg'][val]))))
        print(rows[-1], flush=True)
tab = pd.DataFrame(rows); tab.to_csv(HERE / 'selection.csv', index=False)
best = tab.loc[tab.RMSE_GHI.idxmin()]
cfg = dict(W=int(best.W), sigma=float(best.sigma), selected_on='2010-08-22..2010-08-31',
           validation_RMSE_GHI=float(best.RMSE_GHI), smart_persistence_RMSE_GHI=rmse_sp)
json.dump(cfg, open(HERE / 'config.json', 'w'), indent=1)
print('chosen', cfg)
