"""
LaTeX tables for the manuscript, generated from the result files so that no number is typed by hand.
    python src/paper_tables.py --logs D:/agent_runs_logs   -> paper/tab_*.tex
"""
import argparse, json
from pathlib import Path
import pandas as pd

RUNS = ['codex_1', 'codex_2', 'codex_3', 'claude_1', 'claude_2', 'claude_3']
NAME = {'smart_persistence': 'Smart persistence', 'lightgbm_baseline': 'LightGBM reference',
        'lightgbm_long': 'LightGBM, 0--300~s lags', 'lasso_long': 'Lasso, 0--300~s lags',
        'advection': 'Cloud-advection persistence'}
REFS = ['advection', 'lightgbm_baseline', 'lightgbm_long', 'lasso_long']
OUT = Path('paper'); OUT.mkdir(exist_ok=True)
nm = lambda m: NAME.get(m, m.replace('_', '\\_'))


def tab_main():
    p = pd.read_csv('results/per_run.csv'); p = p[p.season == 'sep2010'].set_index('model')
    ci = pd.read_csv('results/bootstrap_ci.csv'); ci = ci[ci.season == 'sep2010'].set_index('model')
    rows = []
    for m in ['smart_persistence'] + REFS + RUNS:
        r, c = p.loc[m], ci.loc[m]
        rows.append(f"{nm(m)} & {r.RMSE_GHI:.2f} & [{c.ci95_low:.1f}, {c.ci95_high:.1f}] & {r.MAE_GHI:.2f} & "
                    f"{r.MBE_GHI:+.2f} & {r.nRMSE_GHI:.3f} & {r.RMSE_kt:.4f} & {r.skill_vs_SP:.3f} \\\\")
        if m == 'lasso_long': rows.append('\\midrule')
    (OUT / 'tab_main.tex').write_text('\n'.join(rows).replace(' -', ' $-$') + '\n')


def tab_process(logs):
    a = pd.read_csv('results/per_run.csv'); a = a[a.season == 'sep2010'].set_index('model')
    tl = json.loads(Path('results/agent_timeline.json').read_text())
    selfrep = {  # validation skill reported by each agent in its REPORT.md (period in the note column)
        'codex_1': 0.4433, 'codex_2': 0.442, 'codex_3': 0.4454,
        'claude_1': 0.430, 'claude_2': 0.438, 'claude_3': 0.455}
    # API list prices, USD per 1M tokens (checked 24 Nov 2026): input, cache read, cache write, output
    price = {'codex': (8.0, 0.40, 8.0, 40.0),     # GPT-6.2 Astra; cache writes not reported by Codex -> input rate
             'claude': (4.0, 0.20, 5.0, 20.0)}    # Claude Opus 5.5; 5-min cache write
    rows = []
    for r in RUNS:
        u = json.loads((Path(logs) / r / 'usage.json').read_text())
        pi, pr, pw, po = price[r.split('_')[0]]
        cost = ((u.get('input_uncached') or 0) * pi + (u.get('input_cached') or 0) * pr
                + (u.get('cache_write') or 0) * pw + u['output_tokens'] * po) / 1e6
        cached = u['input_cached'] / u['input_tokens_total'] * 100
        rows.append(f"{nm(r)} & {tl[r]['duration']:.1f} & {len(tl[r]['calls'])} & "
                    f"{u['input_tokens_total']/1e6:.2f} & {cached:.1f} & {u['output_tokens']/1e3:.1f} & {cost:.2f} & "
                    f"{selfrep[r]:.3f} & {a.loc[r, 'skill_vs_SP']:.3f} \\\\")
    (OUT / 'tab_process.tex').write_text('\n'.join(rows) + '\n')


def tab_monthly_segments():
    pooled = pd.read_csv('results/monthly_pooled.csv').set_index('segment')
    kw = pd.read_csv('results/monthly_rank_concordance.csv').set_index('segment')
    lab = {'forward_AP3_ok': '2010-10 to 2011-04', 'forward_AP3_outage': '2011-05 to 2011-10 (AP3 missing)',
           'backward': '2010-03 to 2010-06 (before training)', 'forward_all': '2010-10 to 2011-10'}
    rows = []
    for s in ['forward_AP3_ok', 'forward_AP3_outage', 'backward', 'forward_all']:
        r, k = pooled.loc[s], kw.loc[s]
        p = r.delta_boot_p_two_sided
        rows.append(f"{lab[s]} & {int(r.n_days)} & {r.advection_RMSE:.1f} & {r.lightgbm_baseline_RMSE:.1f} & {r.lightgbm_long_RMSE:.1f} & {r.lasso_long_RMSE:.1f} & {r.codex_mean:.2f} & "
                    f"{r.claude_mean:.2f} & {r.delta_claude_minus_codex:+.2f} [{r.delta_lo:+.2f}, {r.delta_hi:+.2f}] & "
                    f"{k.kendall_W:.2f} ({'$<$0.001' if k.friedman_p < 0.001 else f'{k.friedman_p:.3f}'}) \\\\")
    (OUT / 'tab_monthly_segments.tex').write_text('\n'.join(rows).replace('[-', '[$-$').replace(' -', ' $-$') + '\n')


def tab_monthly_full():
    m = pd.read_csv('results/monthly_metrics.csv')
    t = pd.read_csv('results/monthly_tool_tests.csv').set_index('month')
    piv = m.pivot(index='month', columns='model', values='RMSE_GHI')
    cols = ['smart_persistence'] + REFS + RUNS
    rows = []
    for mo in piv.index:
        v = piv.loc[mo, cols]
        best = v[RUNS].idxmin()
        cells = [f"\\textbf{{{v[c]:.1f}}}" if c == best else f"{v[c]:.1f}" for c in cols]
        p = t.loc[mo, 'dm_p_holm'] if pd.notna(t.loc[mo].get('dm_p_holm')) else t.loc[mo, 'dm_p']
        ptxt = '$<$0.001' if p < 0.001 else f'{p:.3f}'
        rows.append(f"{mo} & " + ' & '.join(cells) + f" & {ptxt} \\\\")
    (OUT / 'tab_monthly_full.tex').write_text('\n'.join(rows) + '\n')


def tab_ablation():
    a = pd.read_csv('results/ap3_ablation.csv').set_index('model')
    rows = [f"{nm(r)} & {a.loc[r, 'RMSE_full']:.2f} & {a.loc[r, 'RMSE_noAP3']:.2f} & {a.loc[r, 'delta_RMSE']:+.2f} & "
            f"{a.loc[r, 'skill_full']:.3f} & {a.loc[r, 'skill_noAP3']:.3f} \\\\" for r in REFS + RUNS]
    (OUT / 'tab_ablation.tex').write_text('\n'.join(rows) + '\n')


def tab_repro(logs):
    # from <logs>/<run>/reproducibility.json written by check_reproducibility.py on the authors' laptop
    def sci(x):
        if x == 0: return '0'
        m, e = f'{x:.1e}'.split('e'); return f'${float(m):.1f}\\times10^{{{int(e)}}}$'
    rows = []
    for r in RUNS:
        d = json.loads((Path(logs) / r / 'reproducibility.json').read_text())
        rows.append(f"{nm(r)} & {d['train_minutes']:.1f} & {d['RMSE_GHI_original']:.4f} & {d['RMSE_GHI_reproduced']:.4f} & "
                    f"{sci(d['delta_RMSE_GHI'])} & {sci(d['pred_max_abs_diff_kt'])} & {d['verdict']} \\\\")
    (OUT / 'tab_repro.tex').write_text('\n'.join(rows).replace('$-', '$-').replace('times10^{-', 'times10^{-') + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--logs', default='D:/agent_runs_logs'); a = ap.parse_args()
    tab_main(); tab_process(a.logs); tab_monthly_segments(); tab_monthly_full(); tab_ablation(); tab_repro(a.logs)
    print('tables written to', OUT)
