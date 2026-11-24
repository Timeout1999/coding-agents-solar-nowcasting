# DH9 irradiance, 60 seconds ahead

On August 20–31, the model reduced GHI RMSE by **44.2%** relative to smart persistence.

| Forecast | Validation GHI RMSE (W/m²) |
| --- | ---: |
| Smart persistence, current DH9 clear-sky index | 239.22 |
| Two-model average | **133.43** |

## Method

Upstream stations can see a cloud transition before it reaches DH9. For each station, the forecaster compares its recent clear-sky index with DH9 at a range of time offsets. It summarizes the match over two trailing timescales, 250 and 1,200 seconds. For example, when a station tends to lead DH9 by 80 seconds, its reading from 20 seconds ago is a candidate for the 60-second forecast.

Two neural networks average their predictions of the DH9 clear-sky index. One learns weights over station readings and two forecasts derived from the time-offset comparisons. The other applies a shared encoder to each station and uses its east/north displacement from DH9 to combine the readings. Both learn a residual correction. Other inputs include 11 observation lags spanning 0–360 seconds, trailing means and standard deviations, time of day, and current clear-sky GHI. All histories restart at a gap in the 10-second series.

## Validation and reproduction

The validation fit used July 1–August 19, 2010 (207,173 forecast–observation pairs). August 20–31 supplied 47,901 pairs for model selection and scoring. Each forecast index was multiplied by clear-sky GHI at the verifying time and compared with measured DH9 GHI. The final six rows of each day have no same-day verifying observation, so they are excluded from scoring. The prediction function still returns forecasts for them.

Run `python train.py --validate` to reproduce the holdout comparison. Run `python train.py` to regenerate `nowcast.pt` from all 62 days and the station coordinates. The intended interpreter is `D:\envs\nowcast\Scripts\python.exe`.
