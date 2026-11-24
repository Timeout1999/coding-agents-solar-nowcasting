import sys
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from features import make_features
_model = lgb.Booster(model_file=str(HERE / 'model/lgbm.txt'))

def predict(df: pd.DataFrame) -> np.ndarray:
    X = make_features(df)
    return df['kt_DH9'].to_numpy() + _model.predict(X)
