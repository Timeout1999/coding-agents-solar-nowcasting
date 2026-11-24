# 60-s ahead GHI nowcast for DH9: report

## Result

Validation used 4-fold cross-validation over contiguous blocks of days from `data/train.csv` (62 days). Each fold leaves out about 15 consecutive days. The error is GHI RMSE at t + 60 s.

| Held-out block | Model RMSE (W/m²) | Smart persistence (W/m²) | Skill |
|---|---|---|---|
| 07-01 … 07-16 | 115.2 | 197.4 | 41.6 % |
| 07-17 … 08-01 | 126.3 | 204.8 | 38.3 % |
| 08-02 … 08-16 | 134.3 | 251.4 | 46.6 % |
| 08-17 … 08-31 | 126.3 | 226.3 | 44.2 % |
| **All rows** | **125.5** | **220.1** | **43.0 %** |

Skill = 1 − RMSE_model / RMSE_persistence. Each fold uses a single model with fixed settings (800 rounds), so early stopping never looks at the held-out block. The submitted model is the average of 3 seeds trained on all 62 days, so it should do about as well or a little better.

## Method

- **Target:** the change in clear-sky index, `kt_DH9(t+60 s) − kt_DH9(t)`. The forecast is `kt_DH9(t)` plus the predicted change, clipped to [0, 2].
- **Model:** LightGBM regression, 63 leaves, learning rate 0.03, 800 rounds, `min_data_in_leaf` 500, feature fraction 0.3, bagging 0.8, L2 penalty 10. The final model averages 3 seeds.
- **Loss weighting:** each sample is weighted by `ghi_cs(t+60 s)²`. With this weight, minimising the squared kt error is exactly the same as minimising the squared GHI error, which is the evaluation metric.
- **Tuning:** three configurations were compared on the same 4 folds. All scored within 0.3 W/m² of each other.

## Features

There are 439 features, all computed in `features.py`. Each uses only rows at or before t, inside a run of rows spaced exactly 10 s apart. A new day or a gap in the data starts a new run.

1. **Current network state:** `kt` for all 17 sensors, and each sensor's difference from DH9.
2. **Lagged values:** each sensor's kt at lags of 10–180 s, taken relative to `kt_DH9(t)`. The far-east sensors (AP1, AP3–AP7, DH5) also get 3-step-smoothed values at lags up to 480 s.
3. **Rolling statistics:** trailing mean and standard deviation over 30 s, 1 min, 3 min and 10 min for every sensor. DH9 also gets its rolling minimum and maximum. Network-wide statistics include mean, std, min, max, the mean of the eastern sensors, and the mean absolute change.
4. **Cloud-motion features:**
   - For each sensor, a 30-min trailing cross-correlation of 10-s kt changes against DH9 over lags of −240 s to +480 s. The lag with the highest correlation is refined by fitting a parabola around the peak, giving the travel-time lag τ_S and its peak correlation.
   - A weighted least-squares fit of the "slowness vector" to all the τ_S values, using the station coordinates. This gives a cloud-motion vector: speed, direction, and the fit residual. The median is about 5–7 m/s toward the WSW, which matches the trade winds.
   - **Advected values:** for each sensor, the kt it measured (τ_S − 60 s) ago, which is what should reach DH9 in 60 s. These are combined across sensors, weighted by distance from the advection line through DH9.
5. **Sun and time:** zenith angle, clear-sky GHI, change in zenith, time of day, and position within the day.

The features with the most gain are the current kt differences between upwind sensors and DH9 (AP3, DH5, DH2, AP1), lagged and smoothed AP7 and AP3 values, the cross-correlation lags and peaks, and the advected values. Adding the cloud-motion block lowered CV RMSE by about 3 W/m².

## Validation of the pipeline

- **Causality:** predicting on a period cut off in the middle of a day gives exactly the same forecasts for the remaining rows as predicting on the whole period (maximum difference 0.0).
- **Input handling:** `predict` returns forecasts in the original row order even when the rows are shuffled. It accepts `time_hst` either as the index or as a column. Missing `kt` values become NaN features, which LightGBM handles. If `kt_DH9(t)` itself is missing, the forecast falls back to the last known DH9 value.

## Files

- `features.py`: shared feature code, with station coordinates copied from `data/stations.csv`.
- `train.py`: rebuilds everything that `predict.py` loads. `python train.py` takes about 6 minutes on 16 threads, and `python train.py --cv` also runs the cross-validation (about 10 minutes in total).
- `model_seed{1,2,3}.txt`, `model_meta.json`: the trained boosters, the feature list and the training settings.
- `predict.py`: `predict(df) -> np.ndarray`. It loads the saved models and does not retrain.
