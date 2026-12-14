# Calibration Revision

Each learned base model is fitted on 2020-2023. A model-specific sigmoid calibrator is fitted only on the first 2024 segment, while class and abstention thresholds are fixed on the later 2024 segment. The 2025+ final test does not participate in these choices. Majority-class prediction is intentionally not calibrated.

| model | horizon | calibration_fit_n | calibration_policy_n | raw_brier | final_brier_score | raw_ece | calibrated_ece |
| --- | --- | --- | --- | --- | --- | --- | --- |
| event_prior | 3.0000 | 57.0000 | 28.0000 | 0.2445 | 0.3374 | 0.0555 | 0.3084 |
| logistic_regression | 3.0000 | 57.0000 | 28.0000 | 0.3206 | 0.3929 | 0.3302 | 0.3545 |
| random_forest | 3.0000 | 57.0000 | 28.0000 | 0.2302 | 0.3226 | 0.0702 | 0.2906 |
| xgboost | 3.0000 | 57.0000 | 28.0000 | 0.2343 | 0.3051 | 0.1041 | 0.2716 |
| event_prior | 7.0000 | 71.0000 | 43.0000 | 0.2311 | 0.2291 | 0.0488 | 0.0359 |
| logistic_regression | 7.0000 | 71.0000 | 43.0000 | 0.4713 | 0.2896 | 0.4585 | 0.2080 |
| random_forest | 7.0000 | 71.0000 | 43.0000 | 0.2372 | 0.2247 | 0.1085 | 0.0087 |
| xgboost | 7.0000 | 71.0000 | 43.0000 | 0.2390 | 0.2277 | 0.0907 | 0.0579 |
| event_prior | 10.0000 | 73.0000 | 49.0000 | 0.2332 | 0.2365 | 0.0518 | 0.0656 |
| logistic_regression | 10.0000 | 73.0000 | 49.0000 | 0.4669 | 0.3445 | 0.4397 | 0.3196 |
| random_forest | 10.0000 | 73.0000 | 49.0000 | 0.2482 | 0.2386 | 0.1584 | 0.1068 |
| xgboost | 10.0000 | 73.0000 | 49.0000 | 0.2281 | 0.2424 | 0.0262 | 0.1112 |

Calibration is not assumed to help. In several horizons the calibrated Brier score or ECE is worse than the raw score, consistent with small 2024 calibration partitions and temporal drift. Both raw and calibrated values are retained so this negative result remains visible.