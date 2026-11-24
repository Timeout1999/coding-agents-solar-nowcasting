"""Lasso reference on long lag windows (pre-specified in ../PRESPEC_strong_references.md).
Target = kt_DH9(t+60 s) - kt_DH9(t). alpha selected on 2010-08-22..08-31, final fit on all training data."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Lasso
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from features import make_features, NAMES

df = pd.read_csv(HERE / '../../agent_task/data/train.csv', index_col='time_hst')
t = pd.to_datetime(df.index)
fut = pd.Series(df['kt_DH9'].to_numpy(), index=t).reindex(t + pd.Timedelta(seconds=60)).to_numpy()
r = fut - df['kt_DH9'].to_numpy()
X = make_features(df)
ok = ~np.isnan(r)
is_val = np.asarray(t >= pd.Timestamp('2010-08-22'))
tr, va = ok & ~is_val, ok & is_val


def fit(mask, alpha):
    mu, sd = X[mask].mean(0), X[mask].std(0)
    sd[sd == 0] = 1.0
    m = Lasso(alpha=alpha, max_iter=5000, tol=1e-4, precompute=True)
    m.fit((X[mask] - mu) / sd, r[mask])
    return m, mu, sd


hist = []
for a in np.logspace(-6, -2.5, 10):
    t0 = time.time()
    m, mu, sd = fit(tr, a)
    rmse = float(np.sqrt(np.mean((m.predict((X[va] - mu) / sd) - r[va]) ** 2)))
    hist.append({'alpha': float(a), 'val_rmse_kt_increment': rmse, 'n_nonzero': int((m.coef_ != 0).sum()),
                 'fit_s': time.time() - t0})
    print(hist[-1], flush=True)
best = min(hist, key=lambda h: h['val_rmse_kt_increment'])['alpha']
m, mu, sd = fit(ok, best)
(HERE / 'model').mkdir(exist_ok=True)
np.savez(HERE / 'model/lasso.npz', coef=m.coef_, intercept=m.intercept_, mu=mu, sd=sd, alpha=best)
json.dump({'alpha_grid': hist, 'alpha': best, 'n_train_final': int(ok.sum()),
           'n_nonzero_final': int((m.coef_ != 0).sum())}, open(HERE / 'model/training_history.json', 'w'), indent=1)
pd.Series(m.coef_, index=NAMES).to_csv(HERE / 'model/coefficients.csv')
print('alpha', best, 'nonzero', int((m.coef_ != 0).sum()))
