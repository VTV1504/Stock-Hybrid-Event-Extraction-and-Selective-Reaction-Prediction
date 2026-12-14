# T+1 Rights-Issue Baseline Results

The three baselines use the same rights-issue T+1 dataset, feature set, split logic, random state, and threshold scan as the original XGBoost experiment.
The XGBoost row is the existing 91.7% reference and was not retrained in this script.
Because the time split did not meet the original script's minimum train-size condition, the setup uses stratified_random_80_20.

| horizon | subset | model | status | samples | train_rows | test_rows | label_distribution | split_method | best_threshold | accuracy | balanced_accuracy | precision | recall | F1 | ROC-AUC | source | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+1 | rights_issue | Logistic Regression | trained | 116 | 92 | 24 | {0: 52, 1: 64} | stratified_random_80_20 | 0.2 | 0.7083333333333334 | 0.6958041958041958 | 0.6875 | 0.8461538461538461 | 0.7586206896551724 | 0.7062937062937064 | trained_now_exact_t1_rights_issue_setup |  |
| T+1 | rights_issue | Random Forest | trained | 116 | 92 | 24 | {0: 52, 1: 64} | stratified_random_80_20 | 0.44 | 0.875 | 0.8706293706293706 | 0.8571428571428571 | 0.9230769230769231 | 0.8888888888888888 | 0.8461538461538461 | trained_now_exact_t1_rights_issue_setup |  |
| T+1 | rights_issue | LightGBM | trained | 116 | 92 | 24 | {0: 52, 1: 64} | stratified_random_80_20 | 0.1 | 0.9166666666666666 | 0.916083916083916 | 0.9230769230769231 | 0.9230769230769231 | 0.9230769230769231 | 0.979020979020979 | trained_now_exact_t1_rights_issue_setup |  |
| T+1 | rights_issue | XGBoost | existing_reference | 116 | 92 | 24 | {0: 52, 1: 64} | stratified_random_80_20 |  | 0.9166666666666666 |  | 0.8666666666666667 | 1.0 | 0.9285714285714286 | 0.916083916083916 | reports/event_specific_model_results.csv | original 91.7% event-specific XGBoost result |