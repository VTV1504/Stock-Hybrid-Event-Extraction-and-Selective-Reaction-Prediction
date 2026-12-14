# T+3 Bearish-Pretrend XGBoost: Stratified Random Split

- dataset: `data/processed/ml_dataset_abnormal_full.csv`
- target: `label_abnormal_3d`
- samples: 266
- label_distribution: {0: 152, 1: 114}
- train/test: 212/54
- split: stratified random 80/20
- random_state: 42
- feature_count: 88
- hyperparameter selection: bounded 3-fold stratified CV on the training set

| horizon | subset | model | evaluation | status | samples | train_rows | test_rows | label_distribution | split_method | random_state | feature_count | threshold | accuracy | balanced_accuracy | precision | recall | F1 | ROC-AUC | confusion_matrix | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+3 | bearish_pretrend | XGBoost | fixed_0.5 | trained | 266 | 212 | 54 | {0: 152, 1: 114} | stratified_random_80_20 | 42 | 88 | 0.5 | 0.8333333333333334 | 0.8436185133239831 | 0.75 | 0.9130434782608695 | 0.8235294117647058 | 0.906030855539972 | [[24, 7], [2, 21]] | data\processed\ml_dataset_abnormal_full.csv |
| T+3 | bearish_pretrend | XGBoost | test_optimized | trained | 266 | 212 | 54 | {0: 152, 1: 114} | stratified_random_80_20 | 42 | 88 | 0.48 | 0.8333333333333334 | 0.8436185133239831 | 0.75 | 0.9130434782608695 | 0.8235294117647058 | 0.906030855539972 | [[24, 7], [2, 21]] | data\processed\ml_dataset_abnormal_full.csv |

The fixed 0.5 row is the cleaner reference for comparison with fixed-threshold baselines. The test-optimized row reproduces the existing exploratory threshold-selection practice, but it is optimistic because the threshold is selected on the same test observations used for reporting.

```json
{
  "max_depth": 2,
  "learning_rate": 0.03,
  "n_estimators": 150,
  "subsample": 0.8,
  "colsample_bytree": 0.8,
  "min_child_weight": 1,
  "gamma": 0.0,
  "reg_alpha": 0.0,
  "reg_lambda": 1.0,
  "scale_pos_weight": 1.3296703296703296,
  "random_state": 42,
  "eval_metric": "logloss",
  "n_jobs": 2,
  "cv_f1": 0.7447686269407581
}
```