# Baseline Model Comparison

All baseline rows are trained on `data/processed/ml_dataset_abnormal_binary.csv`.
XGBoost is retrained in this table on the same dataset, feature set, and split as the baselines.
No archive/mock/demo files are used.

| model | status | samples | coverage | accuracy | precision | recall | F1 | ROC-AUC | split_method | reason | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | trained | 1682 | 1.0 | 0.6577840112201964 | 0.5592417061611374 | 0.8027210884353742 | 0.659217877094972 | 0.7092607926225384 | time_split_adjusted_event_date |  | trained_now_same_dataset_split |
| Random Forest | trained | 1682 | 1.0 | 0.6311360448807855 | 0.5567765567765568 | 0.5170068027210885 | 0.5361552028218695 | 0.6756043706265322 | time_split_adjusted_event_date |  | trained_now_same_dataset_split |
| LightGBM | trained | 1682 | 1.0 | 0.603085553997195 | 0.5426356589147286 | 0.23809523809523808 | 0.3309692671394799 | 0.5651940967317715 | time_split_adjusted_event_date |  | trained_now_same_dataset_split |
| XGBoost | trained | 1682 | 1.0 | 0.5876577840112202 | 0.5 | 0.20068027210884354 | 0.28640776699029125 | 0.6480241261182278 | time_split_adjusted_event_date |  | trained_now_same_dataset_split |