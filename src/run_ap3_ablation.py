"""
Controlled AP3-outage experiment: the main test set (September 2010) with sensor AP3 removed
(ghi_AP3 and kt_AP3 set to NaN on every row, which is what the raw -99999 code becomes after
preprocessing), everything else unchanged. Isolates the effect of losing AP3 from the seasonal
effect seen in 2011-05 ... 2011-10, when AP3 is missing in the raw data.

    python src/run_ap3_ablation.py --runs D:/agent_runs [--test D:/private/test.csv]
    -> test_2010-09_noAP3.csv next to the private test file (keep it private, e.g. D:/private/)
       <model>/eval_noAP3_sep2010/, results/ap3_ablation.csv
"""
import argparse, json, subprocess, sys
from pathlib import Path
import pandas as pd

RUNS = ['codex_1', 'codex_2', 'codex_3', 'claude_1', 'claude_2', 'claude_3']
BASELINES = {'smart_persistence': 'baselines/smart_persistence', 'lightgbm_baseline': 'baselines/lightgbm'}
# additional references (pre-specified in baselines/PRESPEC_strong_references.md); appended AFTER the agent runs
# so that the bootstrap random stream, and hence the intervals already reported for the other models, is unchanged
EXTRA = {'lasso_long': 'baselines/lasso', 'lightgbm_long': 'baselines/lightgbm_long', 'advection': 'baselines/advection'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='D:/agent_runs')
    ap.add_argument('--test', default=next((p for p in ['D:/private/test.csv', 'private/test.csv']
                                           if Path(p).exists()), 'D:/private/test.csv'))
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    src = Path(a.test)
    abl = src.with_name('test_2010-09_noAP3.csv')
    if a.force or not abl.exists():
        d = pd.read_csv(src, index_col='time_hst')
        d['ghi_AP3'] = float('nan'); d['kt_AP3'] = float('nan')
        d.to_csv(abl, float_format='%.5f', na_rep='')
    dirs = {k: Path(v) for k, v in BASELINES.items()}
    dirs.update({r: Path(a.runs) / r for r in RUNS})
    dirs.update({k: Path(v) for k, v in EXTRA.items()})
    rows = []
    for name, d in dirs.items():
        out = d / 'eval_noAP3_sep2010'
        if a.force or not (out / 'metrics.json').exists():
            print('scoring', name, flush=True)
            subprocess.run([sys.executable, 'evaluate.py', '--run', str(d), '--test', str(abl),
                            '--tag', 'noAP3_sep2010', '--no-causality'], check=True, stdout=subprocess.DEVNULL)
        full = json.loads((d / 'eval' / 'metrics.json').read_text())
        no = json.loads((out / 'metrics.json').read_text())
        sp_full = json.loads((dirs['smart_persistence'] / 'eval' / 'metrics.json').read_text())['RMSE_GHI']
        rows.append(dict(model=name, RMSE_full=full['RMSE_GHI'], RMSE_noAP3=no['RMSE_GHI'],
                         delta_RMSE=no['RMSE_GHI'] - full['RMSE_GHI'],
                         skill_full=1 - full['RMSE_GHI'] / sp_full, skill_noAP3=no['skill_vs_SP'],
                         n_nan_pred=no['n_nan_pred']))
    r = pd.DataFrame(rows)
    Path('results').mkdir(exist_ok=True)
    r.to_csv('results/ap3_ablation.csv', index=False, float_format='%.4f')
    print(r.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
