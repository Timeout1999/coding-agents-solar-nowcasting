import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from features import make_features
_m = np.load(HERE / 'model/lasso.npz')


def predict(df: pd.DataFrame) -> np.ndarray:
    X = (make_features(df) - _m['mu']) / _m['sd']
    return df['kt_DH9'].to_numpy() + X @ _m['coef'] + float(_m['intercept'])
