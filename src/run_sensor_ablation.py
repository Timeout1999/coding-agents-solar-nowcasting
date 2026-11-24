"""
Leave-one-sensor-out test (pre-specified 2026-11-24, before any result): for each of the 16 stations other than
the target DH9, the September 2010 main test is scored again with that station's ghi_<S> and kt_<S> set to
missing on every row (as the preprocessing does for a real outage); nothing else changes, nothing is retrained.
All 6 agent runs and the 3 references are scored (smart persistence uses DH9 only and is unchanged).
    python src/run_sensor_ablation.py --runs D:/agent_runs --test D:/private/test.csv
    -> test_2010-09_no<S>.csv next to the private test file, <model>/eval_no<S>_sep2010/,
       results/sensor_ablation.csv (model x sensor RMSE increase)
"""
import argparse, json, subprocess, sys
from pathlib import Path
import pandas as pd

RUNS = ['codex_1', 'codex_2', 'codex_3', 'claude_1', 'claude_2', 'claude_3']
REFS = {'lightgbm_baseline': 'baselines/lightgbm', 'lightgbm_long': 'baselines/lightgbm_long',
        'lasso_long': 'baselines/lasso', 'advection': 'baselines/advection'}
SENSORS = ['DH1', 'DH2', 'DH3', 'DH4', 'DH5', 'DH6', 'DH7', 'DH8', 'DH10', 'DH11',
           'AP1', 'AP3', 'AP4', 'AP5', 'AP6', 'AP7']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='D:/agent_runs')
    ap.add_argument('--test', default=next((p for p in ['D:/private/test.csv', 'private/test.csv']
                                           if Path(p).exists()), 'D:/private/test.csv'))
    a = ap.parse_args()
    src = Path(a.test)
    dirs = {k: Path(v) for k, v in REFS.items()}
    dirs.update({r: Path(a.runs) / r for r in RUNS})
    base = pd.read_csv(src, index_col='time_hst')
    rows = []
    for s in SENSORS:
        f = src.with_name(f'test_2010-09_no{s}.csv')
        if not f.exists():
            d = base.copy(); d[f'ghi_{s}'] = float('nan'); d[f'kt_{s}'] = float('nan')
            d.to_csv(f, float_format='%.5f', na_rep='')
        for name, d in dirs.items():
            out = d / f'eval_no{s}_sep2010'
            if not (out / 'metrics.json').exists():
                print('scoring', name, 'without', s, flush=True)
                subprocess.run([sys.executable, 'evaluate.py', '--run', str(d), '--test', str(f),
                                '--tag', f'no{s}_sep2010', '--no-causality'], check=True, stdout=subprocess.DEVNULL)
            full = json.loads((d / 'eval' / 'metrics.json').read_text())['RMSE_GHI']
            no = json.loads((out / 'metrics.json').read_text())
            rows.append(dict(model=name, sensor=s, RMSE_full=full, RMSE_removed=no['RMSE_GHI'],
                             delta_RMSE=no['RMSE_GHI'] - full, n_nan_pred=no['n_nan_pred']))
    r = pd.DataFrame(rows)
    r.to_csv('results/sensor_ablation.csv', index=False, float_format='%.4f')
    print(r.pivot(index='model', columns='sensor', values='delta_RMSE')[SENSORS].round(1).to_string())


if __name__ == '__main__':
    main()
