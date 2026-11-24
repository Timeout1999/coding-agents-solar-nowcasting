# 60-s-ahead nowcast of kt_DH9: report

## Method
- **Model:** a LightGBM gradient-boosted tree regressor. It predicts the **increment**
  `kt_DH9(t+60 s) − kt_DH9(t)`. The final forecast is `kt_DH9(t)` plus the predicted increment,
  clipped to [0, 2]. If the model output is missing, the forecast falls back to smart persistence.
- **Final model:** the average of 3 boosters with different seeds. Each has 900 rounds,
  learning rate 0.03, 63 leaves, min_data_in_leaf 200, feature_fraction 0.5,
  bagging 0.8 and L2 = 10. The boosters are trained on all of `train.csv` with no sample weights.
- **Preprocessing:** the input is put on a regular 10-s grid, and missing rows become NaN. All
  features use only `shift(+k)` and trailing rolling windows, so forecasts are strictly causal.
  A test confirms that truncating or scrambling future rows leaves every past forecast unchanged.

## Features (308 in total)
1. **Solar terms:** zenith, its rate of change, ghi_cs and hour.
2. **DH9 history:** kt lags from 0 to 300 s; increments over 10, 30 and 60 s; trailing mean, std,
   max and min (relative to the current kt) over windows of 30 s to 30 min.
3. **Network snapshot:** for each of the 16 other sensors, kt minus kt_DH9 at lags of 0–60 s,
   30-s and 60-s increments, and a 2-min std. Also network mean, std, min and max, and the
   variability of the network mean over 30 min.
4. **Per-sensor advection:** a rolling 30-min correlation between the 10-s increments of each
   sensor and of DH9 at lags of −180 to +180 s. From this come the best lag τ (refined to
   sub-step precision with a parabolic fit) and the peak correlation. For sensors with τ ≥ 60 s,
   the features also include kt_s(t+60−τ) and its change over the previous 60 s.
5. **Cloud-motion vector:** a weighted least-squares fit of a slowness vector **p**, with
   τ_s = **p**·**r**_s over all sensors. This gives cloud speed and direction (median ≈ 8 m/s,
   moving from the ENE, as expected for trade winds) and the fit residual. From the vector come:
   - each sensor's predicted arrival time and cross-wind offset, and its advected value;
   - a combined advected estimate, weighted by cross-wind distance;
   - Gaussian-kernel (σ = 120 m) estimates of the current kt at the upwind points that will be
     over DH9 in 30, 60 and 90 s (`up30`, `up60`, `up90`). `up60` is the most important feature.

Sensor coordinates from `data/stations.csv` are embedded in `predict.py`, converted to local
metres relative to DH9.

## Validation scheme
- **Blocked 4-fold CV by contiguous day blocks:** 62 days, in folds of about 15–16 consecutive
  days each. Each fold trains on the other 3 blocks and uses early stopping on the held-out block.
- **Metric:** RMSE of GHI at t+60 s, where GHI = ghi_cs(t+60) × kt. It is compared with smart
  persistence on the same rows.

## Validation score (single seed, 308 features, unweighted)
| Fold (days) | Model RMSE (W/m²) | Smart persistence (W/m²) | Skill |
|---|---|---|---|
| 1 (Jul 01–16) | 114.2 | 197.4 | 0.422 |
| 2 (Jul 17–Aug 01) | 124.0 | 204.8 | 0.394 |
| 3 (Aug 02–16) | 133.3 | 251.4 | 0.470 |
| 4 (Aug 17–31) | 124.9 | 226.3 | 0.448 |
| **All (pooled)** | **124.3** | **221.0** | **0.438** |

The best iterations were 757, 926, 702 and 1040, so the final model uses 900 rounds.

**Experiments run with the same CV:**
- Lag and network features only: 125.1 W/m² (skill 0.434).
- Adding the motion-vector and upwind-kernel features: 124.3 W/m².
- Weighting samples by ghi_cs or ghi_cs²: 124.5 and 124.8 W/m², so no weighting was used.
- Stronger regularisation: 124.6 W/m².
- Extra kernel widths and space-time upwind samples: 124.4 W/m², not kept.

**Expected test performance:** an RMSE about 43–44 % below smart persistence. The 3-seed
ensemble should be marginally better than the single-seed CV figure.

## Files
- `train.py` regenerates `model_seed{1,2,3}.txt` and `model_meta.json` from `data/train.csv`.
  It takes about 5 minutes on a 16-thread CPU.
- `predict.py` contains `predict(df)`, which loads the saved models and does no retraining. It
  takes about 6 s for 4 days of data.
