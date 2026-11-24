# Pre-specification of two additional reference models
Written 2026-11-24 08:06 UTC, before either model was trained or scored on any test month.
Motivation: a reviewer may ask whether the agents' margin over the LightGBM reference (lags 0-60 s, 103 features)
reflects a weak reference. Both models below use only data/train.csv, are configured once, and are selected
only on the validation block 2010-08-22..08-31 (as the existing reference). Their scores on September 2010 and
on the monthly tests will be reported whatever they are; no setting will be changed after seeing test scores.

## A. Lasso on long lag windows (literature approach: Yang et al., Sol. Energy 2015, 114, 314-326)
- Target: 60-s increment of kt_DH9, i.e. kt_DH9(t+60) - kt_DH9(t).
- Features: kt of all 17 sensors at lags 0, 10, ..., 300 s (31 lags x 17 = 527), looked up by time stamp
  within the data (gaps/day starts give NaN).
- Missing values (deterministic, causal): a missing lag is replaced by the same sensor's value at lag 0;
  if that is missing too, by kt_DH9 at lag 0.
- Standardisation with mean/std of the training rows.
- alpha chosen from 10 values logspace(-6, -2.5) by RMSE of kt on 08-22..08-31 after fitting on 07-01..08-21;
  final model refitted on 07-01..08-31 with the chosen alpha. sklearn Lasso, max_iter 5000, tol 1e-4.
## B. LightGBM with long lag windows (sensitivity: same model class as the reference, more inputs)
- Same target, hyper-parameters, seed and early stopping as baselines/lightgbm.
- Features: kt of all 17 sensors at lags 0, 10, ..., 300 s (527), their 60-s changes (17), zenith (1) = 545.

# Pre-specification of a physical cloud-advection reference (C)
Written 2026-11-24 13:33 UTC, before the model was implemented, run on the validation block or scored on any
test month. Motivation: a reviewer may ask why no reference uses cloud motion, which the agents estimated and
which is standard for sensor networks. Same rules as A and B: only data/train.csv and stations.csv are used,
settings are chosen once on the validation block 2010-08-22..08-31, and all test scores are reported as obtained.

## C. Cloud-advection persistence (no training)
Literature: cross-correlation method for cloud speed from ground sensors (Hinkelman et al. 2011/2013 on the
Oahu grid; Jamaly & Kleissl, Sol. Energy 2017); network advection forecast (Lonij et al., Sol. Energy 2013).
At every time t, using only rows <= t inside the same contiguous 10-s segment:
1. Cross-correlation: for every station s != DH9, Pearson correlation between the 10-s increments
   dk_s(t'-m) and dk_DH9(t') over the trailing W rows, for m = -30..+30 rows (+-300 s); at least W/3 valid
   pairs. Peak m*, parabolic sub-step refinement; tau_s = 10 (m* + delta) s; rho_s = peak correlation.
2. Quality control: station s is used if rho_s >= 0.3 and m* is not at the edge of the search range.
3. Cloud-motion vector: weighted least squares tau_s = p . r_s (r_s = position of s relative to DH9, m;
   weights rho_s^2); at least 3 stations; speed 1/|p| must lie in 1..30 m/s; otherwise no vector.
4. Advection: each station with a valid kt and lead L_s = p . r_s - 60 s in [0, 300] s contributes
   kt_s(t - L_s) (linear interpolation in time) with weight exp(-d_s^2 / (2 sigma^2)), d_s = cross-wind
   distance of s from DH9. Forecast kt_DH9(t+60) = weighted mean.
5. Fallback: smart persistence kt_DH9(t) whenever step 3 or 4 yields nothing (no vector, no eligible
   station, or total weight < 0.05). Missing stations are skipped (no imputation).
Settings chosen on 2010-08-22..08-31 (GHI RMSE of the scored rows), grid fixed here:
   W in {60, 180} rows (10, 30 min), sigma in {75, 150, 300} m  -> 6 combinations.
Then frozen and applied unchanged to September 2010, the 17 monthly tests and the sensor-removal tests.
