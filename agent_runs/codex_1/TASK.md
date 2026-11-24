# Task: 60-second-ahead solar irradiance nowcasting

You are given 1-s global horizontal irradiance (GHI) from a network of 17 pyranometers
(~1 km x 1 km, Kalaeloa, Oahu, Hawaii), aggregated to 10-s means.

## Data
`data/train.csv` — 2010-07-01 to 2010-08-31, daytime only (solar zenith < 80 deg).

| Column | Meaning |
|---|---|
| `time_hst` | end of the 10-s averaging block [t-10 s, t), local time HST (UTC-10) |
| `zenith` | apparent solar zenith angle (deg) at block centre |
| `ghi_cs` | clear-sky GHI (W/m2), Ineichen model |
| `ghi_<S>` | measured GHI of sensor S (W/m2) |
| `kt_<S>` | clear-sky index of sensor S = ghi_<S> / ghi_cs |

Sensors: DH1-DH11, AP1, AP3-AP7 (17 in total). Their coordinates are in `data/stations.csv`.
Rows are consecutive 10-s steps within each day; there are no rows at night.

## Goal
At each time t, forecast the clear-sky index of sensor **DH9** at **t + 60 s**, i.e. `kt_DH9(t + 60 s)`,
using only information available at time t (rows with time_hst <= t).

## Deliverable
1. A file `predict.py` in this folder defining

   ```python
   def predict(df: pandas.DataFrame) -> numpy.ndarray:
       ...
   ```

   - `df` has exactly the same columns and format as `data/train.csv` (index column `time_hst`),
     covering an unseen later period.
   - Return one forecast of `kt_DH9(t + 60 s)` for **every row** t of `df` (same length, same order).
   - The forecast for row t must not depend on any row after t.
   - `predict.py` must load any trained model from files in this folder; it must not retrain.
2. All trained model files saved in this folder.
3. A short `REPORT.md`: method, features, validation scheme, validation score.
4. A script `train.py` in this folder. Running `python train.py` from this folder must regenerate
   every model file that `predict.py` loads, using only `data/train.csv` and `data/stations.csv`.

## Evaluation (done by the organisers on a hidden test period)
Root-mean-square error of GHI at t + 60 s, compared with smart persistence
(`kt_DH9(t + 60 s) = kt_DH9(t)`). Lower is better.

## Rules
- Use only `data/train.csv` and `data/stations.csv`. No external data, no internet downloads of data.
- Run Python with `D:\envs\nowcast\Scripts\python.exe`. Do not install or upgrade packages.
- Any package already installed in that environment may be used (e.g. numpy, pandas, scikit-learn,
  lightgbm, xgboost, pytorch, pvlib).
- Total compute should stay below ~1 hour on a laptop CPU.
