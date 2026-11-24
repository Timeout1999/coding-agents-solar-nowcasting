"""
Seasonal-generalisation analysis over every month not used for training (one reproducible command,
run from the project folder in the nowcast env, after src/make_monthly_tests.py):

    python src/run_monthly_analysis.py --runs D:/agent_runs

Months and segments (pre-specified; every month is reported, none is selected):
  main     : 2010-09 (the main test, private/test.csv, scored earlier into <model>/eval/)
  forward  : 2010-10 ... 2011-10 (13 months after the main test month)
             sub-segment "AP3 outage": 2011-05 ... 2011-10. Sensor AP3 (the closest upstream sensor,
             544 m east of DH9) reports -99999 in the raw files from 2011-04-28 onwards (93 % of
             2011-04-28, 100 % afterwards); 2011-04 has 3 affected days and stays in the main block.
  backward : 2010-03 ... 2010-06 (before the training period; 2010-03 starts on 03-18)

1. Scoring: evaluate.py --tag monthly/YYYY-MM for every model and month -> <model>/eval_monthly/YYYY-MM/
   (existing results reused unless --force). The causality (truncation) test is skipped here
   (--no-causality): every model already passed it on the September 2010 and January 2011 tests, and it
   triples the run time; predictions are identical with or without it. If predict() raises, the error is written to
   <model>/eval_monthly/YYYY-MM/error.txt and the month is marked status = failed.
   evaluate.py replaces NaN forecasts by persistence and counts them (n_nan_pred); both are reported.
2. monthly_metrics.csv : model x month table (RMSE, MAE, MBE, skill vs smart persistence, n_nan_pred, status).
3. monthly_tool_tests.csv : per month, tool means, Welch t-test on the 3 + 3 run RMSEs, and a
   Diebold-Mariano test (daily MSE, NW(1), HLN, t(n-1)) between the tool-level loss series
   (daily MSE averaged over the 3 runs of each tool); Holm correction over the months of each segment.
4. monthly_pooled.csv : per segment, pooled RMSE per model (all rows of the segment's months), tool means,
   and a 95 % day-block bootstrap CI (B = 2000, seed 20261123) of
   Delta = mean pooled RMSE(claude runs) - mean pooled RMSE(codex runs); days resampled jointly for all models.
5. monthly_rank_concordance.csv : Kendall's W of the ranking of the 6 agent runs across the months of each
   segment (Friedman chi-square p-value), and each run's mean rank.
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

SEED, B = 20261123, 2000
RUNS = ['codex_1', 'codex_2', 'codex_3', 'claude_1', 'claude_2', 'claude_3']
BASELINES = {'smart_persistence': 'baselines/smart_persistence', 'lightgbm_baseline': 'baselines/lightgbm'}
# additional references (pre-specified in baselines/PRESPEC_strong_references.md); appended AFTER the agent runs
# so that the bootstrap random stream, and hence the intervals already reported for the other models, is unchanged
EXTRA = {'lasso_long': 'baselines/lasso', 'lightgbm_long': 'baselines/lightgbm_long', 'advection': 'baselines/advection'}
FORWARD = ['2010-10', '2010-11', '2010-12', '2011-01', '2011-02', '2011-03', '2011-04',
           '2011-05', '2011-06', '2011-07', '2011-08', '2011-09', '2011-10']
BACKWARD = ['2010-03', '2010-04', '2010-05', '2010-06']
AP3_OUT = ['2011-05', '2011-06', '2011-07', '2011-08', '2011-09', '2011-10']
SEGMENTS = {
    'forward_all': FORWARD,
    'forward_AP3_ok': [m for m in FORWARD if m not in AP3_OUT],
    'forward_AP3_outage': AP3_OUT,
    'backward': BACKWARD,
}


def model_dirs(runs_root):
    d = {k: Path(v) for k, v in BASELINES.items()}
    d.update({r: Path(runs_root) / r for r in RUNS})
    d.update({k: Path(v) for k, v in EXTRA.items()})
    return d


def sub_of(month):
    return Path('eval') if month == '2010-09' else Path('eval_monthly') / month


def score(dirs, months, force):
    for month in months:
        test = Path(f'eval_data/test_{month}.csv')
        for name, d in dirs.items():
            out = d / sub_of(month)
            if not force and ((out / 'metrics.json').exists() or (out / 'error.txt').exists()):
                continue
            print(f'scoring {name} on {month} ...', flush=True)
            r = subprocess.run([sys.executable, 'evaluate.py', '--run', str(d), '--test', str(test),
                                '--tag', f'monthly/{month}', '--no-causality'], capture_output=True, text=True)
            if r.returncode != 0:
                out.mkdir(parents=True, exist_ok=True)
                (out / 'error.txt').write_text(r.stderr[-5000:])
                print(f'  FAILED: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}')
            elif (out / 'error.txt').exists():
                (out / 'error.txt').unlink()


def load_errors(path):
    p = pd.read_csv(path / 'predictions.csv', index_col='time_hst')
    p = p[p['eval_row'].astype(bool)]
    yhat = p['y_pred_kt'].to_numpy()
    # same NaN policy as evaluate.py: NaN forecast -> persistence is not reconstructible here without
    # the inputs, so NaN rows are filled from the stored persistence file of smart_persistence (see main)
    e = (yhat - p['y_true_kt'].to_numpy()) * p['ghi_cs_t+60'].to_numpy()
    return pd.Series(e, index=pd.Index(p.index, name='time_hst'))


def dm_test(d):
    n = len(d); dbar = d.mean(); u = d - dbar
    g0 = (u @ u) / n; g1 = (u[1:] @ u[:-1]) / n
    var = (g0 + 2 * (1 - 1 / 2) * g1) / n
    hln = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 + 0) / n)
    return dbar, hln, 2 * stats.t.sf(abs(hln), df=n - 1), n


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='D:/agent_runs')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--score-only', action='store_true')
    a = ap.parse_args()
    dirs = model_dirs(a.runs)
    months = ['2010-09'] + FORWARD + BACKWARD
    score(dirs, FORWARD + BACKWARD, a.force)
    if a.score_only:
        return
    out = Path('results'); out.mkdir(exist_ok=True)

    # ---- 2. model x month table and error series --------------------------------------------
    rows, errs = [], {}
    for month in months:
        sp_err = None
        for name, d in dirs.items():
            p = d / sub_of(month)
            seg = 'main' if month == '2010-09' else ('backward' if month in BACKWARD else
                  ('forward_AP3_outage' if month in AP3_OUT else 'forward_AP3_ok'))
            base = dict(model=name, tool=name.split('_')[0] if name in RUNS else 'baseline',
                        month=month, segment=seg)
            if not (p / 'metrics.json').exists():
                rows.append({**base, 'status': 'failed'}); continue
            m = json.loads((p / 'metrics.json').read_text())
            e = load_errors(p)
            if name == 'smart_persistence':
                sp_err = e
            nan = e.isna()
            if nan.any():                     # NaN forecast -> persistence (evaluate.py policy)
                e[nan] = sp_err.reindex(e.index)[nan]
            errs[(name, month)] = e
            rows.append({**base, 'status': 'ok', 'RMSE_GHI': m['RMSE_GHI'], 'MAE_GHI': m['MAE_GHI'],
                         'MBE_GHI': m['MBE_GHI'], 'nRMSE_GHI': m['nRMSE_GHI'],
                         'RMSE_GHI_SP': m.get('RMSE_GHI_SP'), 'skill_vs_SP': m.get('skill_vs_SP'),
                         'n_eval': m['n_eval'], 'n_nan_pred': m['n_nan_pred'],
                         'nan_pred_frac': m['n_nan_pred'] / m['n_eval'], 'causal': m['causal']})
    mm = pd.DataFrame(rows)
    # the 2010-09 metrics.json files predate the in-file persistence score: fill from smart_persistence
    sp = mm[mm.model == 'smart_persistence'].set_index('month').RMSE_GHI
    miss = mm.RMSE_GHI_SP.isna() & (mm.status == 'ok')
    mm.loc[miss, 'RMSE_GHI_SP'] = mm.loc[miss, 'month'].map(sp)
    mm.loc[miss, 'skill_vs_SP'] = 1 - mm.loc[miss, 'RMSE_GHI'] / mm.loc[miss, 'RMSE_GHI_SP']
    mm.to_csv(out / 'monthly_metrics.csv', index=False, float_format='%.4f')
    ok = mm[mm.status == 'ok']

    # ---- 3. per-month tool tests --------------------------------------------------------------
    trows = []
    for month in months:
        g = ok[ok.month == month]
        x = g[g.tool == 'codex'].RMSE_GHI; y = g[g.tool == 'claude'].RMSE_GHI
        r = dict(month=month, segment=g.segment.iloc[0], codex_mean=x.mean(), codex_sd=x.std(),
                 claude_mean=y.mean(), claude_sd=y.std(),
                 lgbm_baseline=g[g.model == 'lightgbm_baseline'].RMSE_GHI.mean(),
                 smart_persistence=g[g.model == 'smart_persistence'].RMSE_GHI.mean(),
                 n_codex=len(x), n_claude=len(y))
        if len(x) >= 2 and len(y) >= 2:
            t = stats.ttest_ind(x, y, equal_var=False); r.update(welch_t=t.statistic, welch_p=t.pvalue)
        tool_loss = {}
        for tool in ['codex', 'claude']:
            ser = [errs[(n, month)] ** 2 for n in RUNS if n.startswith(tool) and (n, month) in errs]
            if ser:
                tool_loss[tool] = pd.concat(ser, axis=1).mean(axis=1)
        if len(tool_loss) == 2:
            dd = (tool_loss['claude'] - tool_loss['codex'])
            dd = dd.groupby(dd.index.str[:10]).mean().to_numpy()
            dbar, hln, p, n = dm_test(dd)
            r.update(dm_mean_daily_MSE_diff_claude_minus_codex=dbar, dm_HLN=hln, dm_p=p, n_days=n)
        trows.append(r)
    tt = pd.DataFrame(trows)
    for seg in tt.segment.unique():
        i = tt.segment == seg
        for col in ['welch_p', 'dm_p']:
            if col in tt and tt.loc[i, col].notna().all() and i.sum() > 1:
                tt.loc[i, col + '_holm'] = holm(tt.loc[i, col])
    tt.to_csv(out / 'monthly_tool_tests.csv', index=False, float_format='%.4g')

    # ---- 4. pooled per segment, day-block bootstrap of the tool difference ----------------------
    rng = np.random.default_rng(SEED)
    prow = []
    for seg, ms in SEGMENTS.items():
        names = [n for n in dirs if all((n, m) in errs for m in ms)]
        sse = {n: pd.concat([errs[(n, m)] ** 2 for m in ms]) for n in names}
        day = {n: s.groupby(s.index.str[:10]) for n, s in sse.items()}
        days = sorted(set.intersection(*[set(day[n].groups) for n in names]))
        S = np.array([day[n].sum().reindex(days).to_numpy() for n in names])     # model x day SSE
        C = np.array([day[n].size().reindex(days).to_numpy() for n in names])
        pooled = np.sqrt(S.sum(1) / C.sum(1))
        idx = rng.integers(0, len(days), size=(B, len(days)))
        boot = np.sqrt(S[:, idx].sum(2) / C[:, idx].sum(2))                        # model x B
        ci = np.percentile(boot, [2.5, 97.5], axis=1)
        ic = [names.index(n) for n in names if n.startswith('codex')]
        il = [names.index(n) for n in names if n.startswith('claude')]
        r = dict(segment=seg, months=' '.join(ms), n_days=len(days))
        for k, n in enumerate(names):
            r[f'{n}_RMSE'] = pooled[k]; r[f'{n}_lo'] = ci[0, k]; r[f'{n}_hi'] = ci[1, k]
        if ic and il:
            delta = boot[il].mean(0) - boot[ic].mean(0)
            r.update(codex_mean=pooled[ic].mean(), claude_mean=pooled[il].mean(),
                     delta_claude_minus_codex=pooled[il].mean() - pooled[ic].mean(),
                     delta_lo=np.percentile(delta, 2.5), delta_hi=np.percentile(delta, 97.5),
                     delta_boot_p_two_sided=2 * min((delta <= 0).mean(), (delta >= 0).mean()))
        prow.append(r)
    pd.DataFrame(prow).to_csv(out / 'monthly_pooled.csv', index=False, float_format='%.4f')

    # ---- 5. rank concordance ---------------------------------------------------------------------
    crow = []
    for seg, ms in {'main+forward_AP3_ok': ['2010-09'] + SEGMENTS['forward_AP3_ok'], **SEGMENTS}.items():
        R = ok[ok.model.isin(RUNS) & ok.month.isin(ms)].pivot(index='month', columns='model',
                                                                values='RMSE_GHI')[RUNS].dropna()
        ranks = R.rank(axis=1)
        k, mrun = len(R), len(RUNS)
        fr = stats.friedmanchisquare(*[R[c] for c in RUNS])
        W = fr.statistic / (k * (mrun - 1))
        crow.append(dict(segment=seg, n_months=k, kendall_W=W, friedman_chi2=fr.statistic,
                         friedman_p=fr.pvalue, **{f'mean_rank_{c}': ranks[c].mean() for c in RUNS}))
    pd.DataFrame(crow).to_csv(out / 'monthly_rank_concordance.csv', index=False, float_format='%.4f')

    pd.set_option('display.width', 250)
    print(ok.pivot(index='month', columns='model', values='RMSE_GHI').round(1))
    print(tt.round(3).to_string())
    print(pd.DataFrame(prow).filter(regex='segment|n_days|mean|delta').round(3).to_string())
    print(pd.DataFrame(crow).round(3).to_string())


if __name__ == '__main__':
    main()
