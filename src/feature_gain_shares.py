"""Share of LightGBM split gain by feature group for the three Claude Code runs (quoted in Section 3.5).
    python src/feature_gain_shares.py --runs D:/agent_runs   -> results/feature_gain_shares.csv"""
import argparse, glob, json
from pathlib import Path
import pandas as pd, lightgbm as lgb

ap = argparse.ArgumentParser(); ap.add_argument('--runs', default='D:/agent_runs'); a = ap.parse_args()
STATIONS = [f'DH{i}' for i in range(1, 12)] + ['AP1', 'AP3', 'AP4', 'AP5', 'AP6', 'AP7']
rows = []
for r in ['claude_1', 'claude_2', 'claude_3']:
    imp = None
    meta = json.loads((Path(a.runs) / r / 'model_meta.json').read_text())
    files = meta.get('model_files') or meta.get('models')        # the files predict.py loads
    files = [f if isinstance(f, str) else f.get('file') for f in files]
    for f in files:
        b = lgb.Booster(model_file=str(Path(a.runs) / r / f))
        s = pd.Series(b.feature_importance('gain'), index=b.feature_name()); imp = s if imp is None else imp + s
    imp = imp / imp.sum()
    adv = [c for c in imp.index if c.startswith(('up', 'adv'))]               # all advection / upwind features
    # features that combine several stations (per-station advected values such as adv_DH2 excluded)
    multi = [c for c in adv if not any(c.endswith('_' + s) for s in STATIONS)]
    rows.append(dict(run=r, AP3_specific=imp[[c for c in imp.index if 'AP3' in c]].sum(),
                     advection_all=imp[adv].sum(), multi_station=imp[multi].sum(),
                     multi_station_names=' '.join(multi),
                     top_feature=imp.idxmax(), top_share=imp.max()))
d = pd.DataFrame(rows); d.to_csv('results/feature_gain_shares.csv', index=False, float_format='%.4f'); print(d.drop(columns='multi_station_names').round(3))
