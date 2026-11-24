# 60-s-ahead nowcast of DH9 clear-sky index

## Method
- **Target:** the change `kt_DH9(t+60 s) − kt_DH9(t)`. The forecast is `kt_DH9(t)` plus the predicted change, clipped to [0, 2].
- **Model:** gradient-boosted trees (LightGBM, L2 loss). It uses 800 rounds, learning rate 0.03, 63 leaves, min 200 rows per leaf, feature/bagging fraction 0.5/0.8 and L2 penalty 10. The final forecast is the average of 3 models trained with different seeds.
- **Loss weighting:** each sample is weighted by `ghi_cs(t+60 s)²`. This makes the kt loss equal to the GHI squared error, which is the evaluation metric.
- **Causality:** every feature is computed only from rows ≤ t. It uses causal shifts and trailing windows, and these restart at every gap in the 10-s time grid (day boundaries or missing rows). I checked this by computing features on a truncated dataset: they match exactly.

## Features (359)
1. **Time and sun:** zenith, clear-sky GHI, time of day, current kt and current GHI of DH9.
2. **DH9 history:** changes in kt over 1–36 steps. Trailing mean, std, min and max over 1, 3, 10 and 30 min, each relative to the current value. Mean absolute 10-s change, as a variability measure.
3. **Network:** for each of the 16 other sensors, `kt_s(t−L) − kt_DH9(t)` for lags L = 0–12, 15 and 18 steps, plus each sensor's own 1- and 3-step changes. Network and east-side means, std, min and max, with rolling versions. The spatial gradient of kt and of its 10-s change, from a least-squares plane fitted across the 17 sensors.
4. **Cloud-motion proxies:** trailing 10-min correlation between the 10-s changes of upwind→downwind sensor pairs (AP7→AP3, AP3→DH5, AP4→AP1, AP3→DH9, AP1→DH9) at lags 0–12. Features are the lag with the highest correlation and its value.
5. **Advection forecasts (the strongest features):** this assumes a frozen cloud pattern moving at constant velocity. The candidates are 182 velocities: 3–16 m/s, coming from 20–140°. For each candidate, the forecast of DH9 at t+60 s is a weighted average of upwind sensors, each read at the past time when the moving cloud pattern was over it. Each sensor is weighted by a Gaussian kernel on its cross-wind distance (σ = 150 m), and values between 10-s steps are interpolated. Every candidate's forecast made 60 s earlier is checked against the DH9 value just observed. The candidate with the lowest trailing error (over 15, 60 and 120 min) is selected, together with a soft-min weighted mix. Features are the selected forecast, its speed and direction, its trailing error, and the trailing error of smart persistence. Further variants use the same selected velocity at 30 s and 90 s horizons, a wider kernel (σ = 350 m), and a fixed 9 m/s from 60° (the climatological trade wind).

Exploratory finding: clouds come from the east-north-east at about 9 m/s. AP3 (≈540 m east of DH9) at time t is the single best predictor of DH9 at t+60 s. AP7 (≈940 m east) is most informative at a 30–40 s lag.

## Validation scheme
Two forward-in-time splits, each trained only on data before the validation period:

| Fold | Train | Validate |
|---|---|---|
| A | Jul 1 – Jul 31 | Aug 1 – Aug 15 |
| B | Jul 1 – Aug 15 | Aug 16 – Aug 31 |

The number of rounds was chosen by early stopping on these folds: the best round was 440–780 on the shorter training sets, so I used 800 for the final model trained on all data.

## Validation score (RMSE of GHI at t + 60 s, W/m²)

| Fold | Smart persistence | Without advection features | **Final features** | Skill vs persistence |
|---|---|---|---|---|
| A (Aug 1–15) | 249.8 | 137.9 | **133.5** | 46.6 % |
| B (Aug 16–31) | 227.8 | 126.7 | **124.2** | 45.5 % |

The pure advection forecast alone, with no machine learning, scores 139 W/m² on fold B. I also tried an MLP on the same features: it scored 127 W/m² on fold B and blending it with LightGBM gained only 0.2 W/m², so it was not kept.

## Files
- `features.py`: feature engineering, shared by training and prediction.
- `train.py`: builds features from `data/train.csv` and `data/stations.csv`, then trains and saves `model_seed{0,1,2}.txt` and `model_meta.json` (about 2.5 min on a laptop CPU).
- `predict.py`: `predict(df)` loads the saved models and returns one kt forecast per row, in the input order. Station coordinates are stored in `model_meta.json`, so prediction does not need the `data/` folder. Missing inputs fall back to persistence.
