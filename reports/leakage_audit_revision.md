# Leakage Audit Revision

## Classification

| status | area | finding | action |
| --- | --- | --- | --- |
| SAFE | Future-column exclusion | Training selectors exclude close_a_plus, stock/post/abnormal/market outcome returns, and labels by prefix. | Retain and add an explicit allow/deny regression test. |
| SAFE | Pipeline preprocessing | SimpleImputer and OneHotEncoder are placed inside sklearn Pipeline/ColumnTransformer and fit with model training. | Use only raw-NaN revision inputs; do not consume globally imputed legacy exports. |
| CONFIRMED LEAKAGE | Classification threshold | Legacy `train_experiment` calls `optimize_threshold(y_test, probabilities, ...)` and reports metrics on the same test labels. | Select threshold on 2024 calibration only; freeze it for 2025+ final test. |
| CONFIRMED LEAKAGE | Global feature scaling | `event_signal_score` uses 1st/99th percentiles of the complete dataset before chronological splitting. | Exclude this legacy feature in revision experiments or fit its transform on train only. |
| CONFIRMED LEAKAGE | Global volume regime | Event-specific abnormal-volume categories use complete-dataset quartiles before splitting. | Exclude `event_type_x_abnormal_volume` unless implemented as a train-fitted transformer. |
| POTENTIAL LEAKAGE | Legacy global imputation | `src/ml_dataset_builder.py` imputes each exported dataset using medians/modes computed before model splitting. | Revision training starts from the non-imputed abnormal full/event-window artifact and uses train-fitted preprocessing. |
| POTENTIAL LEAKAGE | Subgroup discovery | High-signal zones and thresholds were compared using evaluation performance, including random-split fallback results. | Any subgroup rule must be selected using train/calibration data only and frozen before final test. |
| POTENTIAL LEAKAGE | Feature/permutation importance | Legacy permutation importance is calculated on the reported test partition and can influence subsequent manual feature/subgroup choices. | Use calibration importance for decisions; final-test importance is descriptive only after protocol freeze. |
| UNKNOWN | Prediction timestamp | Features include close_a and volume_a, but article data lacks reliable intraday timestamps. | Define revision prediction timestamp as after event-session close; do not claim pre-close deployment. |
| UNKNOWN | Price adjustment convention | Price source metadata identifies real vnstock/CafeF data but not a verified raw-versus-adjusted dual series. | Document convention; do not fabricate raw-price robustness. |

## Code Evidence

- `scripts/train_research_xgboost.py:305`: `thresholds, best_threshold = optimize_threshold(y_test, probabilities, horizon, experiment)`
- `scripts/train_research_xgboost.py:375`: `perm = permutation_importance(model, X_test, y_test, n_repeats=3, random_state=42, scoring="f1")`
- `src/labels/advanced_labeling.py:160`: `low = numeric.quantile(0.01)`
- `src/labels/advanced_labeling.py:161`: `high = numeric.quantile(0.99)`
- `src/features/event_specific_features.py:138`: `regime.loc[volume >= volume.quantile(0.75)] = "high_volume"`
- `src/features/event_specific_features.py:139`: `regime.loc[volume <= volume.quantile(0.25)] = "low_volume"`
- `src/ml_dataset_builder.py:60`: `full = impute_feature_columns(full, feature_columns)`
- `src/ml_dataset_builder.py:61`: `binary = impute_feature_columns(binary, feature_columns)`

## Revision Gate

The revision pipeline must fail if a selected feature starts with a future/target prefix, must fit preprocessing on train only, and must record that model selection, calibration, classification threshold, subgroup rule, and abstention threshold were determined without final-test labels.

## Before/After Policy

Legacy metrics remain preserved as historical exploratory results. New revision metrics will be written under `reports/results/` and may be lower; they are controlling because they use the clean chronological protocol.