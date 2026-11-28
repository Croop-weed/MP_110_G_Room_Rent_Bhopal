# Stage 4 Results

## Method
PSI uses 10 equal-width bins spanning the cleaned training reference range. Values outside that range are counted in the first/last bins; missing values are excluded. A 0.5 pseudo-count is added to each bin before calculating proportions and the PSI logarithm.
Later data is sorted by date and record_id. The first 70% is used with cleaned train.csv for retraining; only the final 30% is used for v1/v2 evaluation. The preprocessing pipeline is fitted only on retraining data.

## PSI
| Feature | PSI | Interpretation |
|---|---:|---|
| room_area_sqft | 2.501566 | high |
| distance_to_campus_km | 0.045026 | low |
| wifi_mbps | 0.041918 | low |
| building_age_yr | 0.037213 | low |
| sharing | 0.016815 | low |
| meals_per_day | 0.011063 | low |

Most drifted feature: **room_area_sqft**.

## Locality MAE (v1 on all later.csv rows)
| Locality | Records | MAE |
|---|---:|---:|
| Market Side | 133 | 8764.871491 |
| Sector West | 106 | 3873.848850 |
| Sector East | 61 | 3538.929723 |

Worst-performing locality: **Market Side**.

## Retraining and Promotion
Chronological later split: 210 training rows and 90 evaluation rows.
v1 MAE: 5273.110859; v2 MAE: 1957.277682.
Absolute MAE improvement: 3315.833178 rupees.
Relative improvement: 62.8819% (promotion threshold: 15%).
Decision: **promote**. v2 was registered as version 3; current champion is version 3.

## Holdout
Wrote 250 predictions to `predictions/holdout_predictions.csv`.
