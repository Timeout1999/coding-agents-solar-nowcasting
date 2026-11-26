"""Margins of the agent runs over the references, month by month (quoted in Section 3.4).
For every month: worst agent run = highest RMSE of the six runs; margin to a reference = RMSE(reference) - RMSE(worst
agent run), in W m-2 and relative to the reference RMSE. Minimum over the 12 complete months / all 18 months.
Also: months in which the cloud-advection persistence beats smart persistence, and its skill range.
    python src/monthly_margins.py   -> results/monthly_margins.csv, results/monthly_margins_summary.json
Reads results/monthly_metrics.csv (src/run_monthly_analysis.py)."""
import json
import pandas as pd

RUNS = ['codex_1', 'codex_2', 'codex_3', 'claude_1', 'claude_2', 'claude_3']
REFS = ['advection', 'lightgbm_baseline', 'lightgbm_long', 'lasso_long']
m = pd.read_csv('results/monthly_metrics.csv')
R = m.pivot(index='month', columns='model', values='RMSE_GHI')
S = m.pivot(index='month', columns='model', values='skill_vs_SP')
complete = [x for x in R.index if not ('2011-05' <= x <= '2011-10')]      # AP3 missing 2011-05 .. 2011-10

worst = R[RUNS].max(axis=1)
rows = []
for month in R.index:
    r = dict(month=month, complete=month in complete, worst_run=R.loc[month, RUNS].idxmax(), worst_RMSE=worst[month])
    best_ref = R.loc[month, REFS].min()
    r['best_ref'] = R.loc[month, REFS].idxmin()
    r['margin_best_ref_W'] = best_ref - worst[month]
    r['margin_best_ref_pct'] = 100 * (best_ref - worst[month]) / best_ref
    for ref in REFS:
        r[f'margin_{ref}_W'] = R.loc[month, ref] - worst[month]
        r[f'margin_{ref}_pct'] = 100 * (R.loc[month, ref] - worst[month]) / R.loc[month, ref]
    rows.append(r)
d = pd.DataFrame(rows)
d.to_csv('results/monthly_margins.csv', index=False, float_format='%.3f')

c = d[d.complete]
lgbm_W = d[['margin_lightgbm_baseline_W', 'margin_lightgbm_long_W']].min(axis=1)
lgbm_p = d[['margin_lightgbm_baseline_pct', 'margin_lightgbm_long_pct']].min(axis=1)
summary = dict(
    n_complete_months=len(c),
    complete_all_four_refs_min_W=round(c.margin_best_ref_W.min(), 2), at_W=c.loc[c.margin_best_ref_W.idxmin(), 'month'],
    complete_all_four_refs_min_pct=round(c.margin_best_ref_pct.min(), 2), at_pct=c.loc[c.margin_best_ref_pct.idxmin(), 'month'],
    all18_both_lightgbm_min_W=round(lgbm_W.min(), 2), all18_both_lightgbm_min_W_at=d.month[lgbm_W.idxmin()],
    all18_both_lightgbm_min_pct=round(lgbm_p.min(), 2), all18_both_lightgbm_min_pct_at=d.month[lgbm_p.idxmin()],
    all18_advection_min_W=round(d.margin_advection_W.min(), 2), all18_advection_min_W_at=d.month[d.margin_advection_W.idxmin()],
    all18_advection_min_pct=round(d.margin_advection_pct.min(), 2), all18_advection_min_pct_at=d.month[d.margin_advection_pct.idxmin()],
    advection_beats_SP_months=int((R.advection < R.smart_persistence).sum()),
    advection_loses_to_SP=list(R.index[R.advection >= R.smart_persistence]),
    advection_skill_min=round(S.advection.min(), 3), advection_skill_max=round(S.advection.max(), 3))
json.dump(summary, open('results/monthly_margins_summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
