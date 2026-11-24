"""
Unified evaluator for every run (baselines and LLM-agent runs).

Usage:
    python evaluate.py --run <run_dir> [--test D:/private/test.csv] [--ref baselines/smart_persistence]

<run_dir>/predict.py must define   predict(df: pd.DataFrame) -> np.ndarray
  df  : test inputs, same columns/format as train.csv (index column time_hst)
  out : one forecast of kt_DH9 at (t + 60 s) for every row t, len == len(df)

Target and metrics
  y(t)      = kt_DH9(t + 60 s)   (only rows where t+60 s exists on the same day)
  GHI_hat   = kt_hat * GHI_cs(t + 60 s)
  RMSE, MAE, MBE on kt and GHI; nRMSE = RMSE_GHI / mean(GHI)
  skill     s = 1 - RMSE_GHI(model) / RMSE_GHI(smart persistence)

Causality (leakage) test
  predict() is also called on the test set truncated at K = 5 fixed cut points.
  Forecasts on the common prefix must equal the full-run forecasts (|diff| < 1e-6).
  Any difference => the model used information after t (or test-set statistics).

Smart persistence is scored on the same rows of the same test file, so the skill is always
computed against the matching reference (needed for the second, out-of-season test set).

Outputs written to <run_dir>/eval/ (or <run_dir>/eval_<tag>/ with --tag): predictions.csv, metrics.json
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

TARGET, H_STEPS = 'kt_DH9', 6          # 6 x 10 s = 60 s
CUTS = [0.15, 0.35, 0.55, 0.75, 0.9]


def load_predict(run_dir: Path):
    sys.path.insert(0, str(run_dir.resolve()))
    spec = importlib.util.spec_from_file_location('predict_mod', run_dir / 'predict.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.predict


def make_truth(df: pd.DataFrame):
    t = pd.to_datetime(df.index)
    tf = t + pd.Timedelta(seconds=10 * H_STEPS)
    pos = pd.Series(np.arange(len(df)), index=t)
    j = pos.reindex(tf).to_numpy()
    ok = ~np.isnan(j)
    y = np.full(len(df), np.nan); cs = np.full(len(df), np.nan)
    y[ok] = df[TARGET].to_numpy()[j[ok].astype(int)]
    cs[ok] = df['ghi_cs'].to_numpy()[j[ok].astype(int)]
    return y, cs


def metrics(y, yhat, cs):
    e_kt = yhat - y
    e_g = yhat * cs - y * cs
    rmse_g = float(np.sqrt(np.mean(e_g ** 2)))
    return dict(RMSE_kt=float(np.sqrt(np.mean(e_kt ** 2))), MAE_kt=float(np.mean(np.abs(e_kt))),
                MBE_kt=float(np.mean(e_kt)), RMSE_GHI=rmse_g,
                MAE_GHI=float(np.mean(np.abs(e_g))), MBE_GHI=float(np.mean(e_g)),
                nRMSE_GHI=rmse_g / float(np.mean(y * cs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--test', default=next((p for p in ['D:/private/test.csv', 'private/test.csv']
                                           if Path(p).exists()), 'D:/private/test.csv'))
    ap.add_argument('--ref', default=None, help='unused, kept for backward compatibility')
    ap.add_argument('--tag', default=None, help='output folder eval_<tag> instead of eval')
    ap.add_argument('--no-causality', action='store_true',
                    help='skip the truncation test (used for the monthly re-scoring of models already '
                         'shown to be causal on the main and winter tests); causal = null in metrics.json')
    a = ap.parse_args()
    run = Path(a.run)
    df = pd.read_csv(a.test, index_col='time_hst')
    predict = load_predict(run)

    t0 = time.time()
    yhat = np.asarray(predict(df.copy()), dtype=float).ravel()
    infer_s = time.time() - t0
    assert len(yhat) == len(df), f'predict returned {len(yhat)} values for {len(df)} rows'

    # causality test
    max_diff = 0.0
    for c in ([] if a.no_causality else CUTS):
        n = int(c * len(df))
        part = np.asarray(predict(df.iloc[:n].copy()), dtype=float).ravel()
        d = np.abs(part - yhat[:n]); d = d[~np.isnan(d)]
        max_diff = max(max_diff, float(d.max()) if d.size else 0.0)
    causal = None if a.no_causality else bool(max_diff < 1e-6)

    y, cs = make_truth(df)
    valid = ~np.isnan(y) & ~np.isnan(df[TARGET].to_numpy())
    n_nan_pred = int(np.isnan(yhat[valid]).sum())
    yhat_f = np.where(np.isnan(yhat), df[TARGET].to_numpy(), yhat)   # NaN -> persistence
    m = metrics(y[valid], yhat_f[valid], cs[valid])

    sp = metrics(y[valid], df[TARGET].to_numpy()[valid], cs[valid])
    m['RMSE_GHI_SP'] = sp['RMSE_GHI']
    m['skill_vs_SP'] = 1 - m['RMSE_GHI'] / sp['RMSE_GHI']
    m.update(n_eval=int(valid.sum()), n_nan_pred=n_nan_pred, causal=causal,
             causality_max_diff=max_diff, inference_s=infer_s)

    out = run / ('eval' if not a.tag else f'eval_{a.tag}'); out.mkdir(parents=True, exist_ok=True)
    m['test_file'] = str(a.test)
    pd.DataFrame({'y_true_kt': y, 'y_pred_kt': yhat, 'ghi_cs_t+60': cs, 'eval_row': valid},
                 index=df.index).to_csv(out / 'predictions.csv', float_format='%.5f')
    (out / 'metrics.json').write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))


if __name__ == '__main__':
    main()
