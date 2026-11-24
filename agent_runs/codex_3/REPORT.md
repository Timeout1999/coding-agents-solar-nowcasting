# DH9 solar nowcast

The forecast is the mean of two neural networks trained to predict the DH9 clear-sky index 60 seconds ahead. Each network learns how much weight to give each station's recent observations. Training emphasizes high-irradiance errors by weighting squared index error by 0.06 + (target-time clear-sky GHI / 850)^2. Auxiliary targets include DH9 at 30 and 90 seconds and five other stations at 60 seconds.

## Forecast inputs

- Recent clear-sky indices and trailing means from all 17 stations, network variability, solar zenith and local time.
- Cloud travel times inferred from station-pair delays over the preceding 5, 20 and 60 minutes. The station coordinates and delays identify which past readings may reach DH9 at the forecast time.
- Spatial interpolations for 24 possible directions, nine speeds and two crosswind correlation lengths. Recent errors at DH9 and nearby stations determine how much weight each interpolation receives. A forecast first contributes an error 60 seconds after issue, when its outcome is known.

History restarts after any gap in the 10-second sequence. At the start of a sequence, the first reading supplies unavailable lags. The predictor returns a value for every row, including the last six of each day.

## Validation

The chronological development split used July 1 through August 19, 2010 for fitting and August 20 through 31 for model selection and scoring. The score covers all 47,901 issue times with a measurement exactly 60 seconds later. We multiplied each predicted index by clear-sky GHI at the target time and compared it with measured DH9 GHI.

| Forecast | GHI RMSE (W/m²) |
|---|---:|
| Smart persistence | 239.22 |
| DH9 ensemble | **132.66** |

The ensemble reduced validation RMSE by **44.54%** relative to smart persistence.

## Reproduction

Run `D:\envs\nowcast\Scripts\python.exe train.py` to rebuild `nowcast.pt` from the two supplied CSVs. Add `--validate` to reproduce the holdout comparison before fitting the delivered ensemble on all 62 days.
