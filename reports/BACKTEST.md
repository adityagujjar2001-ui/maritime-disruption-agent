# Backtest report: daily container-vessel count

Daily forecast origins. Models are refitted each quarter on rows whose target day precedes the quarter, so no origin
sees anything after itself. Variants and fallbacks were chosen on 2022-01-01 to 2024-12-31.
The holdout below (2025-01-01 to 2026-07-12) was scored once, after that choice was frozen.

## Holdout, D+1 to D+7, all eight chokepoints

| model | n | MAE | RMSE | WAPE | R2 | bias |
|---|---|---|---|---|---|---|
| Production | 31024 | 4.39 | 7.12 | 14.64 | 0.94 | 0.05 |
| XGBoost alone | 31024 | 4.43 | 7.13 | 14.78 | 0.94 | 0.01 |
| Same weekday last week (lag 7) | 31024 | 6.02 | 9.63 | 20.09 | 0.89 | 0.05 |
| Same weekday, 4-week mean | 31024 | 4.75 | 7.59 | 15.84 | 0.93 | 0.06 |
| 7-day mean | 31024 | 4.68 | 7.62 | 15.62 | 0.93 | 0.05 |
| 28-day mean | 31024 | 4.49 | 7.27 | 14.97 | 0.94 | 0.06 |
| SARIMAX | 31024 | 4.42 | 7.24 | 14.76 | 0.94 | 0.10 |

WAPE is in percent; MAE, RMSE and bias are in vessels a day.

Differences in WAPE with 95% block-bootstrap intervals (28-day blocks). An interval that includes zero is a tie.

| Comparison | Difference (points) | 95% interval |
|---|---|---|
| Production minus xgb direct anchored | -0.14 | -0.27 to -0.04 |
| Production minus seasonal naive | -5.46 | -6.11 to -4.80 |
| Production minus seasonal ma4 | -1.20 | -1.49 to -0.96 |
| Production minus ma7 | -0.98 | -1.37 to -0.62 |
| Production minus ma28 | -0.34 | -0.47 to -0.22 |
| Production minus sarimax | -0.12 | -0.23 to +0.00 |

## By horizon (production)

D+8 to D+16 exist because PortWatch data is 2 to 8 days old when it is read.

| horizon | MAE | RMSE | WAPE | R2 | bias | lag-7 WAPE |
|---|---|---|---|---|---|---|
| 1 | 4.34 | 6.96 | 14.50 | 0.94 | 0.04 | 20.08 |
| 2 | 4.38 | 7.10 | 14.62 | 0.94 | 0.03 | 20.08 |
| 3 | 4.40 | 7.13 | 14.67 | 0.94 | 0.05 | 20.09 |
| 4 | 4.38 | 7.14 | 14.63 | 0.94 | 0.07 | 20.10 |
| 5 | 4.39 | 7.17 | 14.65 | 0.94 | 0.06 | 20.11 |
| 6 | 4.40 | 7.16 | 14.67 | 0.94 | 0.05 | 20.10 |
| 7 | 4.41 | 7.18 | 14.71 | 0.94 | 0.06 | 20.10 |
| 8 | 4.41 | 7.17 | 14.73 | 0.94 | 0.09 | 19.87 |
| 9 | 4.43 | 7.22 | 14.78 | 0.94 | 0.11 | 19.89 |
| 10 | 4.42 | 7.21 | 14.75 | 0.94 | 0.10 | 19.88 |
| 11 | 4.43 | 7.23 | 14.80 | 0.94 | 0.11 | 19.89 |
| 12 | 4.43 | 7.22 | 14.78 | 0.94 | 0.11 | 19.90 |
| 13 | 4.43 | 7.21 | 14.78 | 0.94 | 0.10 | 19.92 |
| 14 | 4.44 | 7.23 | 14.82 | 0.94 | 0.11 | 19.92 |
| 15 | 4.47 | 7.26 | 14.91 | 0.94 | 0.10 | 20.04 |
| 16 | 4.47 | 7.24 | 14.91 | 0.94 | 0.09 | 20.03 |

## By chokepoint, D+1 to D+7 (production)

| portname | MAE | RMSE | WAPE | R2 | bias | lag-7 WAPE | 80% band holds |
|---|---|---|---|---|---|---|---|
| Suez Canal | 2.13 | 2.70 | 23.71 | 0.00 | 0.00 | 32.24 | 79% |
| Bab el-Mandeb Strait | 2.06 | 2.54 | 32.89 | 0.00 | 0.06 | 45.63 | 77% |
| Strait of Hormuz | 3.94 | 5.47 | 29.65 | 0.62 | 0.31 | 36.24 | 75% |
| Panama Canal | 1.62 | 2.03 | 20.55 | 0.28 | 0.04 | 26.91 | 80% |
| Malacca Strait | 5.77 | 7.37 | 9.42 | -0.02 | 0.30 | 13.02 | 81% |
| Taiwan Strait | 9.90 | 15.00 | 11.06 | 0.06 | -0.24 | 16.19 | 82% |
| Gibraltar Strait | 4.45 | 5.66 | 13.80 | 0.06 | -0.07 | 18.33 | 78% |
| Cape of Good Hope | 5.22 | 6.80 | 25.68 | 0.02 | 0.02 | 34.95 | 79% |

**Read R² here, not in the pooled table.** Pooled R² is 0.94 only because some chokepoints are always
busier than others. Inside 6 of the 8 chokepoints it is below 0.10: daily counts scatter around a slowly moving level, and no
model tested here predicts which day will be high or low. The forecast is a good estimate of the level and its band.

Production is the mean of XGBoost and SARIMAX, except for Suez Canal, where the 28-day mean was better on the selection window.

## WAPE by chokepoint and horizon (production)

| portname | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 |
|---|---|---|---|---|---|---|---|
| Bab el-Mandeb Strait | 33.1 | 33.0 | 32.9 | 32.9 | 32.8 | 32.7 | 32.8 |
| Cape of Good Hope | 25.6 | 25.8 | 25.7 | 25.7 | 25.6 | 25.6 | 25.7 |
| Gibraltar Strait | 13.8 | 13.8 | 13.8 | 13.8 | 13.8 | 13.7 | 13.8 |
| Malacca Strait | 9.4 | 9.4 | 9.4 | 9.4 | 9.4 | 9.4 | 9.4 |
| Panama Canal | 20.6 | 20.5 | 20.5 | 20.5 | 20.5 | 20.6 | 20.6 |
| Strait of Hormuz | 28.7 | 29.5 | 29.9 | 29.4 | 29.7 | 30.1 | 30.3 |
| Suez Canal | 23.9 | 23.8 | 23.7 | 23.7 | 23.7 | 23.6 | 23.7 |
| Taiwan Strait | 10.8 | 11.0 | 11.1 | 11.1 | 11.1 | 11.1 | 11.2 |

## Choosing the XGBoost variant (selection window, D+1 to D+7)

| XGBoost variant | WAPE |
|---|---|
| xgb_direct_raw | 14.78 |
| xgb_direct_ext | 14.71 |
| xgb_direct_anchored | 14.54 |
| xgb_pooled_horizon | 14.57 |
| xgb_per_port | 15.02 |

## Other targets, same frozen setup

| Target | Production WAPE | lag-7 WAPE |
|---|---|---|
| n_container | 14.63 | 20.09 |
| n_total | 10.34 | 14.17 |
| capacity_container | 19.59 | 26.66 |

## Do traffic signals warn before a disruption?

Ten catalogued events. "Once published" counts an alert only after PortWatch had released that day's data.

| Signal | Warned before onset | Same, once published | Flagged within 7 days after | False-alert days | Normal weeks alerting |
|---|---|---|---|---|---|
| index_causal_threshold | 1/10 | 1/10 | 3/10 | 4.1% | 9% |
| index_moderate_or_above | 0/10 | 0/10 | 3/10 | 0.4% | 1% |
| index_high_or_above | 0/10 | 0/10 | 0/10 | 0.0% | 0% |
| notebook_system_warning | 4/10 | 1/10 | 4/10 | 4.2% | 18% |

Ten events are too few to tell these detection rates from luck. Only traffic could be tested: no archive exists of
past weather forecasts, headlines, GDACS alerts or notices, so the external factors are not calibrated.
