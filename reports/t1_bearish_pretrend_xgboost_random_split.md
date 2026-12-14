# T+1 Bearish-Pretrend XGBoost: Stratified Random Split

- samples: 228
- label_distribution: {0: 130, 1: 98}
- train/test: 182/46
- split: stratified random 80/20
- random_state: 42
- feature_count: 88
- hyperparameter selection: bounded 3-fold stratified CV on the training set

| horizon | subset | model | evaluation | status | samples | train_rows | test_rows | label_distribution | split_method | random_state | feature_count | threshold | accuracy | balanced_accuracy | precision | recall | F1 | ROC-AUC | confusion_matrix | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+1 | bearish_pretrend | XGBoost | fixed_0.5 | trained | 228 | 182 | 46 | {0: 130, 1: 98} | stratified_random_80_20 | 42 | 88 | 0.5 | 0.8260869565217391 | 0.8346153846153846 | 0.75 | 0.9 | 0.8181818181818182 | 0.9115384615384615 | [[20, 6], [2, 18]] | data\processed\ml_dataset_abnormal_full.csv |
| T+1 | bearish_pretrend | XGBoost | test_optimized | trained | 228 | 182 | 46 | {0: 130, 1: 98} | stratified_random_80_20 | 42 | 88 | 0.54 | 0.8913043478260869 | 0.8923076923076922 | 0.8571428571428571 | 0.9 | 0.8780487804878049 | 0.9115384615384615 | [[23, 3], [2, 18]] | data\processed\ml_dataset_abnormal_full.csv |

The fixed-threshold row is the cleaner reference. The optimized row follows the exploratory test-threshold practice used by prior event-specific experiments and may be optimistic.

```json
{
  "max_depth": 2,
  "learning_rate": 0.03,
  "n_estimators": 150,
  "subsample": 1.0,
  "colsample_bytree": 0.8,
  "min_child_weight": 1,
  "gamma": 0.0,
  "reg_alpha": 0.0,
  "reg_lambda": 1.0,
  "scale_pos_weight": 1.3333333333333333,
  "random_state": 42,
  "eval_metric": "logloss",
  "n_jobs": 2,
  "cv_f1": 0.818188789203282
}
```