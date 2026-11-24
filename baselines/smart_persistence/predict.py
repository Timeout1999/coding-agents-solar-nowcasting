"""Smart persistence: kt_DH9(t + 60 s) = kt_DH9(t)  (clear-sky index persistence)."""
import numpy as np, pandas as pd

def predict(df: pd.DataFrame) -> np.ndarray:
    return df['kt_DH9'].to_numpy(dtype=float)
