# Selective Prediction Revision

The selection score is calibrated confidence `max(p, 1-p)`. Its threshold is chosen only on the second 2024 calibration segment under the configured minimum coverage/sample constraints. Final-test confidence is never searched for a better cut-off.

| model | horizon | selection_threshold | selective_coverage | selective_abstention_rate | selective_risk | selective_selective_accuracy | selective_f1 | selective_roc_auc | aurc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| event_prior | 3.0000 | 0.5000 | 1.0000 | 0.0000 | 0.5355 | 0.4645 | 0.5800 | 0.5382 | 0.4667 |
| logistic_regression | 3.0000 | 0.5000 | 1.0000 | 0.0000 | 0.6672 | 0.3328 | 0.2211 | 0.3007 | 0.5332 |
| random_forest | 3.0000 | 0.5000 | 1.0000 | 0.0000 | 0.4379 | 0.5621 | 0.6253 | 0.6277 | 0.3284 |
| xgboost | 3.0000 | 0.5000 | 1.0000 | 0.0000 | 0.4541 | 0.5459 | 0.6167 | 0.6437 | 0.3615 |
| event_prior | 7.0000 | 0.5000 | 1.0000 | 0.0000 | 0.3687 | 0.6313 | 0.1980 | 0.5121 | 0.2838 |
| logistic_regression | 7.0000 | 0.7175 | 0.1645 | 0.8355 | 0.7234 | 0.2766 | 0.3200 | 0.5341 | 0.6280 |
| random_forest | 7.0000 | 0.6936 | 0.1505 | 0.8495 | 0.3178 | 0.6822 | 0.4938 | 0.7102 | 0.4689 |
| xgboost | 7.0000 | 0.6849 | 0.1797 | 0.8203 | 0.3377 | 0.6623 | 0.5517 | 0.7386 | 0.4523 |
| event_prior | 10.0000 | 0.6886 | 0.8888 | 0.1112 | 0.3742 | 0.6258 | 0.0000 | 0.4854 | 0.3158 |
| logistic_regression | 10.0000 | 0.6796 | 0.9073 | 0.0927 | 0.4495 | 0.5505 | 0.2429 | 0.4555 | 0.3343 |
| random_forest | 10.0000 | 0.6926 | 0.9291 | 0.0709 | 0.4624 | 0.5376 | 0.2566 | 0.4315 | 0.4056 |
| xgboost | 10.0000 | 0.6741 | 0.9607 | 0.0393 | 0.4438 | 0.5562 | 0.1011 | 0.4494 | 0.3760 |

The clean protocol does not reproduce the earlier high-accuracy subgroup claims. At T+3 the policy retained 100% coverage. T+7 identifies a narrow exploratory region for Random Forest/XGBoost, but coverage is only about 15%-18% and ticker-clustered intervals are wide. T+10 does not establish a stable high-accuracy regime. Full risk-coverage curves and AURC are therefore primary evidence rather than a single favorable point.