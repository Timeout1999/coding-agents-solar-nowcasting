"""
All post-run analyses in one reproducible command (run from the project folder, nowcast env):

    python src/run_analysis.py --runs D:/agent_runs

1. Out-of-season test: scores every model on eval_data/test_2011-01.csv
   (evaluate.py --tag winter -> <run>/eval_winter/). Existing results are reused unless --force.
2. Per-run table for both test sets (September 2010 = main test; January 2011 = winter test).
3. 95 % confidence intervals of RMSE_GHI by day-block bootstrap
   (resample whole days with replacement, B = 2000, seed 20261123).
4. Pairwise Diebold-Mariano tests on daily mean squared GHI error differentials,
   Newey-West variance with 1 lag, Harvey-Leybourne-Newbold small-sample correction, t(n-1) p-values.
5. Tool-level mean and sample standard deviation over the 3 repetitions; Welch t-test on RMSE_GHI.

Outputs (results/): per_run.csv, tool_summary.csv, bootstrap_ci.csv, dm_<season>.csv,
analysis_env.txt (python + package versions used for this analysis).
"""
import argparse, json, platform, subprocess, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

SEED, B = 20261123, 2000
RUNS = ['codex_1', 'codex_2', 'codex_3', 'claude_1', 'claude_2', 'claude_3']
BASELINES = {'smart_persistence': 'baselines/smart_persistence', 'lightgbm_baseline': 'baselines/lightgbm'}
# additional references (pre-specified in baselines/PRESPEC_strong_references.md); appended AFTER the agent runs
# so that the bootstrap random stream, and hence the intervals already reported for the other models, is unchanged
EXTRA = {'lasso_long': 'baselines/lasso', 'lightgbm_long': 'baselines/lightgbm_long', 'advection': 'baselines/advection'}
SEASONS = {'sep2010': ('eval', None), 'jan2011': ('eval_winter', 'eval_data/test_2011-01.csv')}


def model_dirs(runs_root):
    d = {k: Path(v) for k, v in BASELINES.items()}
    d.update({r: Path(runs_root) / r for r in RUNS})
    d.update({k: Path(v) for k, v in EXTRA.items()})
    return d


def load_errors(run_dir, sub):
    p = pd.read_csv(run_dir / sub / 'predictions.csv', index_col='time_hst')
    p = p[p['eval_row'].astype(bool)]
    e = (p['y_pred_kt'] - p['y_true_kt']) * p['ghi_cs_t+60']
    return pd.Series(e.to_numpy(), index=pd.Index(p.index.str[:10], name='day'))


def day_block_ci(err, rng):
    days = err.index.unique()
    sse = (err ** 2).groupby(level=0).sum().reindex(days).to_numpy()
    cnt = err.groupby(level=0).size().reindex(days).to_numpy()
    idx = rng.integers(0, len(days), size=(B, len(days)))
    boot = np.sqrt(sse[idx].sum(1) / cnt[idx].sum(1))
    return np.percentile(boot, [2.5, 97.5])


def dm_test(e1, e2):
    d = ((e1 ** 2) - (e2 ** 2)).groupby(level=0).mean().to_numpy()   # daily loss differential
    n = len(d); dbar = d.mean(); u = d - dbar
    g0 = (u @ u) / n; g1 = (u[1:] @ u[:-1]) / n
    var = (g0 + 2 * (1 - 1 / 2) * g1) / n                              # Newey-West, 1 lag
    dm = dbar / np.sqrt(var)
    h = 1
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(hln), df=n - 1)
    return dbar, hln, p, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='D:/agent_runs')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    out = Path('results'); out.mkdir(exist_ok=True)
    dirs = model_dirs(a.runs)

    # 1. winter scoring
    for name, d in dirs.items():
        if a.force or not (d / 'eval_winter' / 'metrics.json').exists():
            print(f'scoring {name} on January 2011 ...', flush=True)
            subprocess.run([sys.executable, 'evaluate.py', '--run', str(d), '--test',
                            SEASONS['jan2011'][1], '--tag', 'winter'], check=True,
                           stdout=subprocess.DEVNULL)

    rows, ci_rows = [], []
    rng = np.random.default_rng(SEED)
    errs = {s: {} for s in SEASONS}
    for name, d in dirs.items():
        for season, (sub, _) in SEASONS.items():
            m = json.loads((d / sub / 'metrics.json').read_text())
            e = load_errors(d, sub)
            errs[season][name] = e
            lo, hi = day_block_ci(e, rng)
            tool = name.split('_')[0] if name in RUNS else 'baseline'
            rows.append(dict(model=name, tool=tool, season=season, RMSE_GHI=m['RMSE_GHI'],
                             MAE_GHI=m['MAE_GHI'], MBE_GHI=m['MBE_GHI'], nRMSE_GHI=m['nRMSE_GHI'],
                             RMSE_kt=m['RMSE_kt'], skill_vs_SP=m.get('skill_vs_SP'),
                             causal=m['causal'], n_eval=m['n_eval']))
            ci_rows.append(dict(model=name, season=season, RMSE_GHI=m['RMSE_GHI'],
                                ci95_low=lo, ci95_high=hi, n_days=e.index.nunique()))
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out / 'per_run.csv', index=False, float_format='%.4f')
    pd.DataFrame(ci_rows).to_csv(out / 'bootstrap_ci.csv', index=False, float_format='%.3f')

    # 5. tool summary
    agents = per_run[per_run.tool.isin(['codex', 'claude'])]
    summ = agents.groupby(['season', 'tool'])[['RMSE_GHI', 'MAE_GHI', 'nRMSE_GHI', 'skill_vs_SP']] \
                 .agg(['mean', 'std', 'min', 'max'])
    summ.columns = ['_'.join(c) for c in summ.columns]
    welch = {}
    for season in SEASONS:
        x = agents[(agents.season == season) & (agents.tool == 'codex')].RMSE_GHI
        y = agents[(agents.season == season) & (agents.tool == 'claude')].RMSE_GHI
        t = stats.ttest_ind(x, y, equal_var=False)
        welch[season] = (t.statistic, t.pvalue)
    summ['welch_t_codex_vs_claude'] = [welch[s][0] for s, _ in summ.index]
    summ['welch_p'] = [welch[s][1] for s, _ in summ.index]
    summ.to_csv(out / 'tool_summary.csv', float_format='%.4f')

    # 4. Diebold-Mariano, all pairs
    for season in SEASONS:
        dm_rows = []
        names = list(dirs)
        for a_, b_ in combinations(names, 2):
            e1, e2 = errs[season][a_], errs[season][b_]
            dbar, stat, p, n = dm_test(e1, e2)
            dm_rows.append(dict(model_A=a_, model_B=b_, mean_daily_MSE_diff=dbar, DM_HLN=stat,
                                p_value=p, n_days=n,
                                better=(a_ if dbar < 0 else b_) if p < 0.05 else 'n.s.'))
        pd.DataFrame(dm_rows).to_csv(out / f'dm_{season}.csv', index=False, float_format='%.4g')

    import lightgbm, sklearn, torch, scipy
    env = [f'python {platform.python_version()}', f'numpy {np.__version__}', f'pandas {pd.__version__}',
           f'scipy {scipy.__version__}', f'lightgbm {lightgbm.__version__}', f'scikit-learn {sklearn.__version__}',
           f'torch {torch.__version__}', f'platform {platform.platform()}',
           f'bootstrap B={B} seed={SEED}; DM: daily loss differential, NW(1), HLN, t(n-1)']
    (out / 'analysis_env.txt').write_text('\n'.join(env) + '\n')
    pd.set_option('display.width', 200)
    print(per_run.pivot(index='model', columns='season', values='RMSE_GHI').round(2))
    print(summ.round(3).T)


if __name__ == '__main__':
    main()
