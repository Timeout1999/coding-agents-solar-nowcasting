"""LightGBM reference with long lag windows (0-300 s, 545 features). Target = kt_DH9(t+60 s) - kt_DH9(t) (residual on persistence).
Train 2010-07-01..08-21, validation (early stopping) 08-22..08-31. Seed 42, deterministic."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from features import make_features

df = pd.read_csv(HERE / '../../agent_task/data/train.csv', index_col='time_hst')
t = pd.to_datetime(df.index)
fut = pd.Series(df['kt_DH9'].to_numpy(), index=t).reindex(t + pd.Timedelta(seconds=60)).to_numpy()
r = fut - df['kt_DH9'].to_numpy()
X = make_features(df)
ok = ~np.isnan(r)
is_val = np.asarray(t >= pd.Timestamp('2010-08-22'))
tr, va = ok & ~is_val, ok & is_val

params = dict(objective='regression', learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              seed=42, deterministic=True, force_row_wise=True, num_threads=4, verbose=-1)
hist = {}
model = lgb.train(params, lgb.Dataset(X[tr], r[tr]), num_boost_round=3000,
                  valid_sets=[lgb.Dataset(X[tr], r[tr]), lgb.Dataset(X[va], r[va])],
                  valid_names=['train', 'val'],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.record_evaluation(hist)])
(HERE / 'model').mkdir(exist_ok=True)
model.save_model(str(HERE / 'model/lgbm.txt'), num_iteration=model.best_iteration)
json.dump({'params': params, 'best_iteration': model.best_iteration,
           'n_train': int(tr.sum()), 'n_val': int(va.sum()),
           'history_l2': {k: v['l2'] for k, v in hist.items()}},
          open(HERE / 'model/training_history.json', 'w'))
imp = pd.Series(model.feature_importance('gain'), index=X.columns).sort_values(ascending=False)
imp.to_csv(HERE / 'model/feature_importance_gain.csv')
print('best_iter', model.best_iteration, 'val RMSE kt', np.sqrt(hist['val']['l2'][model.best_iteration - 1]))
print(imp.head(10))
