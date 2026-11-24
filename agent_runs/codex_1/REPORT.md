# One-minute irradiance forecast for DH9

The model estimates how cloud shadows are moving across the 17 stations. For each of 129 candidate velocities, it translates past sensor locations into a moving coordinate frame and uses kriging to forecast DH9. A second bank of 64 linear filters captures propagation patterns in the training data. These filters use station readings from 0, 20, 50, 100 and 180 seconds ago. Training groups half-hour windows with similar fitted coefficients, then fits one filter to each group.

Two neural networks trained with different seeds blend the kriging forecasts, the empirical filters and lagged station readings. Their inputs include recent forecast errors at DH9 and across the network, station-level means and variability, current clear-sky GHI and local time. An error enters the history only once its verifying observation arrives. Histories reset at each gap in the 10-second series, and inference uses fixed model weights. The training loss gives higher weight to bright conditions, when the same index error produces a larger GHI error.

## Validation

The chronological development split fits the filters and neural networks on July 1 through August 19, 2010 and scores August 20 through 31. This split informed the training duration. Only origins with an observed target exactly 60 seconds later enter the score. This leaves 47,901 forecasts, each converted to GHI by multiplying the predicted clear-sky index by clear-sky GHI at the target time.

| Forecast | GHI RMSE (W/m²) |
|---|---:|
| Smart persistence | 239.22 |
| Model ensemble | **133.17** |

The ensemble reduced RMSE by **44.33%** on this split.

The delivered checkpoint uses all 255,074 eligible training origins across the 62 days. In the specified Python environment, run `python train.py` to rebuild it or `python train.py --validate` to reproduce the development split.
