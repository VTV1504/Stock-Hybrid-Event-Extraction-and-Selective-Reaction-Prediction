# Purged and Embargoed Split Report

- Maximum label horizon: T+10 trading sessions
- Purge duration: 10 trading sessions
- Embargo duration: 2 trading sessions
- Train: 2020-01-01 to 2023-12-31
- Calibration: 2024-01-01 to 2024-12-31
- Final test: 2025-01-01 to 2026-05-20

| partition | original | purged | embargoed | missing_outcome | final | event_min | event_max | outcome_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 989 | 0 | 0 | 0 | 989 | 2020-12-30 | 2023-12-11 | 2023-12-25 |
| calibration_fit | 83 | 12 | 0 | 0 | 71 | 2024-01-22 | 2024-06-03 | 2024-06-17 |
| calibration_policy | 57 | 13 | 1 | 0 | 43 | 2024-07-04 | 2024-12-12 | 2024-12-26 |
| final_test | 886 | 0 | 0 | 29 | 857 | 2025-01-07 | 2026-05-05 | 2026-05-19 |

All retained train/calibration outcome windows end within their own partition. Final-test rows were never used for model, hyperparameter, probability-calibration, classification-threshold, or selection-threshold decisions.