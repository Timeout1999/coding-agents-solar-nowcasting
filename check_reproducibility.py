"""
Reproducibility check for one agent run.

Usage (from the project folder, nowcast env active):
    python check_reproducibility.py --run D:/agent_runs/claude_1

Procedure
  1. Copy only the *source* of the run into D:/agent_runs_repro/<name>/:
     data/, TASK.md and every *.py / *.md file. Trained model files are NOT copied.
  2. Run `python train.py` in that copy (same interpreter, timeout --timeout-min).
  3. Score the copy with evaluate.py on the hidden test set.
  4. Compare with the original run's eval/: test RMSE_GHI and per-row predictions.

Verdict
  exact      : predictions identical (max |diff| < 1e-6)
  close      : |delta RMSE_GHI| < --tol W/m2 (default 1.0)
  different  : trained and scored, but |delta RMSE_GHI| >= tol
  failed     : train.py missing, crashed, timed out, or predict.py could not load the new models

Output: <logs>/<name>/reproducibility.json (+ train stdout/stderr in the same folder)
"""
import argparse, json, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--repro-root', default='D:/agent_runs_repro')
    ap.add_argument('--logs', default='D:/agent_runs_logs')
    ap.add_argument('--test', default=None, help='passed to evaluate.py (default: its own default)')
    ap.add_argument('--timeout-min', type=float, default=120)
    ap.add_argument('--tol', type=float, default=1.0)
    a = ap.parse_args()

    run = Path(a.run).resolve()
    name = run.name
    copy = Path(a.repro_root) / name
    log_dir = Path(a.logs) / name
    log_dir.mkdir(parents=True, exist_ok=True)
    res = {'run': str(run), 'copy': str(copy), 'date': time.strftime('%Y-%m-%d %H:%M')}

    def finish(verdict, **kw):
        res.update(kw, verdict=verdict)
        (log_dir / 'reproducibility.json').write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        sys.exit(0)

    orig_metrics = run / 'eval' / 'metrics.json'
    if not orig_metrics.exists():
        sys.exit(f'Score the original run first: python evaluate.py --run {run}')
    if not (run / 'train.py').exists():
        finish('failed', reason='train.py not found in run folder')

    # 1. copy source only
    if copy.exists():
        shutil.rmtree(copy)
    copy.mkdir(parents=True)
    shutil.copytree(run / 'data', copy / 'data')
    copied = []
    for f in run.iterdir():
        if f.is_file() and (f.suffix in ('.py', '.md')):
            shutil.copy2(f, copy / f.name)
            copied.append(f.name)
    res['copied_files'] = sorted(copied)
    res['not_copied'] = sorted(f.name for f in run.iterdir()
                               if f.is_file() and f.name not in copied)

    # 2. retrain
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, 'train.py'], cwd=copy, capture_output=True,
                           text=True, timeout=a.timeout_min * 60)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = -1, str(e.stdout or ''), f'TIMEOUT after {a.timeout_min} min'
    res['train_minutes'] = round((time.time() - t0) / 60, 2)
    res['train_returncode'] = rc
    (log_dir / 'repro_train_stdout.txt').write_text(out or '', encoding='utf-8')
    (log_dir / 'repro_train_stderr.txt').write_text(err or '', encoding='utf-8')
    res['regenerated_files'] = sorted(f.name for f in copy.iterdir()
                                      if f.is_file() and f.name not in copied)
    if rc != 0:
        finish('failed', reason=f'train.py exit code {rc}', stderr_tail=(err or '')[-1500:])

    # 3. score the copy
    cmd = [sys.executable, str(HERE / 'evaluate.py'), '--run', str(copy),
           '--ref', str(HERE / 'baselines' / 'smart_persistence')]
    if a.test:
        cmd += ['--test', a.test]
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if p.returncode != 0 or not (copy / 'eval' / 'metrics.json').exists():
        finish('failed', reason='evaluate.py failed on the retrained copy', stderr_tail=p.stderr[-1500:])

    # 4. compare
    m0 = json.loads(orig_metrics.read_text())
    m1 = json.loads((copy / 'eval' / 'metrics.json').read_text())
    p0 = pd.read_csv(run / 'eval' / 'predictions.csv')['y_pred_kt'].to_numpy()
    p1 = pd.read_csv(copy / 'eval' / 'predictions.csv')['y_pred_kt'].to_numpy()
    d = np.abs(p0 - p1)
    d = d[~np.isnan(d)]
    res.update(RMSE_GHI_original=m0['RMSE_GHI'], RMSE_GHI_reproduced=m1['RMSE_GHI'],
               delta_RMSE_GHI=m1['RMSE_GHI'] - m0['RMSE_GHI'],
               skill_original=m0.get('skill_vs_SP'), skill_reproduced=m1.get('skill_vs_SP'),
               causal_reproduced=m1['causal'],
               pred_max_abs_diff_kt=float(d.max()) if d.size else None,
               pred_mean_abs_diff_kt=float(d.mean()) if d.size else None)
    if d.size and d.max() < 1e-6:
        finish('exact')
    if abs(res['delta_RMSE_GHI']) < a.tol:
        finish('close')
    finish('different')


if __name__ == '__main__':
    main()
