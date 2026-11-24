"""
Collect all scored runs + baselines into one table.

Usage:
    python collect_results.py [--runs D:/agent_runs] [--logs D:/agent_runs_logs]

Reads  <runs>/<tool>_<rep>/eval/metrics.json, <logs>/<tool>_<rep>/run_info.txt
       and baselines/*/eval/metrics.json. Folders whose rep is not a number
       (e.g. claude_pilot) are listed but excluded from the per-tool summary.
Writes results/all_runs.csv      one row per run
       results/summary_by_tool.csv  mean / std / min / max per tool
       results/audit_template.csv   manual code-audit sheet (fill in by hand)
"""
import argparse, json, os
from pathlib import Path
import pandas as pd

COLS = ['RMSE_GHI', 'MAE_GHI', 'MBE_GHI', 'nRMSE_GHI', 'RMSE_kt', 'skill_vs_SP', 'causal', 'n_nan_pred']
AUDIT = ['model_type', 'input_variables', 'lookback_window_s', 'n_sensors_used',
         'uses_upstream_AP_sensors', 'horizon_aligned_60s', 'split_chronological',
         'validation_scheme', 'scaler_fit_on_train_only', 'hyperparameter_tuning',
         'training_time_min', 'reported_val_score', 'human_interventions', 'notes']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='D:/agent_runs' if os.name == 'nt' else '/tmp/agent_runs')
    ap.add_argument('--logs', default='D:/agent_runs_logs' if os.name == 'nt' else '/tmp/agent_runs_logs')
    a = ap.parse_args()
    rows = []
    for d in sorted(Path('baselines').iterdir()):
        f = d / 'eval/metrics.json'
        if f.exists():
            rows.append({'tool': 'baseline_' + d.name, 'rep': 0, 'run': str(d),
                         **json.loads(f.read_text())})
    for d in sorted(Path(a.runs).glob('*_*')):
        tool, rep = d.name.rsplit('_', 1)
        f = d / 'eval/metrics.json'
        r = {'tool': tool, 'rep': int(rep) if rep.isdigit() else rep, 'run': str(d),
             'completed': f.exists()}
        if f.exists():
            r.update(json.loads(f.read_text()))
        rep = Path(a.logs) / d.name / 'reproducibility.json'
        if rep.exists():
            rj = json.loads(rep.read_text())
            r['repro_verdict'] = rj.get('verdict')
            r['repro_delta_RMSE_GHI'] = rj.get('delta_RMSE_GHI')
            r['repro_train_min'] = rj.get('train_minutes')
        info = Path(a.logs) / d.name / 'run_info.txt'
        if not info.exists():
            info = d / 'run_info.txt'          # pilot run kept it in the run folder
        if info.exists():
            r['run_info'] = info.read_text(errors='ignore').strip().replace('\n', ' | ')
        rows.append(r)
    df = pd.DataFrame(rows)
    out = Path('results'); out.mkdir(exist_ok=True)
    keep = ['tool', 'rep', 'run', 'completed'] + [c for c in COLS if c in df] + \
           [c for c in ['repro_verdict', 'repro_delta_RMSE_GHI', 'repro_train_min', 'run_info'] if c in df]
    df = df.reindex(columns=keep)
    df.to_csv(out / 'all_runs.csv', index=False)
    num = [c for c in ['RMSE_GHI', 'MAE_GHI', 'nRMSE_GHI', 'skill_vs_SP'] if c in df]
    main = df[df['rep'].apply(lambda r: isinstance(r, int))]
    s = main.groupby('tool')[num].agg(['mean', 'std', 'min', 'max']).round(4)
    s['n_runs'] = main.groupby('tool').size()
    if 'causal' in main:
        s['n_causal'] = main.groupby('tool')['causal'].apply(lambda x: int((x == True).sum()))
    if 'repro_verdict' in main:
        s['n_reproducible'] = main.groupby('tool')['repro_verdict'].apply(
            lambda x: int(x.isin(['exact', 'close']).sum()))
    s.to_csv(out / 'summary_by_tool.csv')
    agent = main[~main.tool.str.startswith('baseline_')][['tool', 'rep']]
    audit = out / 'audit_template.csv'
    if not audit.exists() and len(agent):
        agent.reindex(columns=['tool', 'rep'] + AUDIT).to_csv(audit, index=False)
    pd.set_option('display.width', 200)
    print(df.drop(columns=['run']).round(4).to_string(index=False))
    print('\n', s)


if __name__ == '__main__':
    main()
