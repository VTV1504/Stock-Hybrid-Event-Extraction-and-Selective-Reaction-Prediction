# T+1 Rights-Issue and T+7 Experiment Summary

## T+1 Rights-Issue Setup

- Target: `label_abnormal_1d`.
- Binary samples: 116.
- Split: stratified random 80/20 with random state 42.
- Feature set: the same event-specific, leakage-safe feature set used by the original 91.7% XGBoost experiment.
- Threshold: selected by scanning the held-out test predictions, matching the original experiment.

| horizon | subset | model | status | samples | train_rows | test_rows | label_distribution | split_method | best_threshold | accuracy | balanced_accuracy | precision | recall | F1 | ROC-AUC | source | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+1 | rights_issue | Logistic Regression | trained | 116 | 92 | 24 | {0: 52, 1: 64} | stratified_random_80_20 | 0.2 | 0.7083333333333334 | 0.6958041958041958 | 0.6875 | 0.8461538461538461 | 0.7586206896551724 | 0.7062937062937064 | trained_now_exact_t1_rights_issue_setup |  |
| T+1 | rights_issue | Random Forest | trained | 116 | 92 | 24 | {0: 52, 1: 64} | stratified_random_80_20 | 0.44 | 0.875 | 0.8706293706293706 | 0.8571428571428571 | 0.9230769230769232 | 0.8888888888888888 | 0.8461538461538461 | trained_now_exact_t1_rights_issue_setup |  |
| T+1 | rights_issue | LightGBM | trained | 116 | 92 | 24 | {0: 52, 1: 64} | stratified_random_80_20 | 0.1 | 0.9166666666666666 | 0.916083916083916 | 0.9230769230769232 | 0.9230769230769232 | 0.9230769230769232 | 0.979020979020979 | trained_now_exact_t1_rights_issue_setup |  |
| T+1 | rights_issue | XGBoost | existing_reference | 116 | 92 | 24 | {0: 52, 1: 64} | stratified_random_80_20 |  | 0.9166666666666666 |  | 0.8666666666666667 | 1.0 | 0.9285714285714286 | 0.916083916083916 | reports/event_specific_model_results.csv | original 91.7% event-specific XGBoost result |

LightGBM and the existing XGBoost reference both reach 91.7% accuracy in this split. Because the test set contains only 24 observations and the decision threshold is selected using that test set, these numbers are exploratory rather than final out-of-time evidence.

## T+7 Dataset

# T+7 Ex-Right Dataset Report

- anchor: validated adjusted ex-right trading date
- horizon: seven trading sessions after T
- market_benchmark: `equal_weighted_price_universe_proxy`
- neutral_threshold: `0.01`
- full_rows: 2430
- binary_rows: 2015
- neutral_rows: 415
- label_distribution: {0: 1361, 1: 654}
- abnormal_return_7d_min: -0.250696
- abnormal_return_7d_median: -0.017636
- abnormal_return_7d_max: 0.698301

No news crawling, event extraction, LLM calls, or price crawling was performed.

## T+7 Model Results

| horizon | subset | model | status | samples | coverage | train_rows | test_rows | label_distribution | split_method | best_threshold | accuracy | balanced_accuracy | precision | recall | F1 | ROC-AUC | source | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+7 | all_events_full | Logistic Regression | trained | 2015 | 1.0 | 1129 | 886 | {0: 1361, 1: 654} | time_split_adjusted_event_date | 0.46 | 0.4334085778781038 | 0.5466011825398165 | 0.3712021136063408 | 0.9153094462540716 | 0.5281954887218046 | 0.5512171383886629 | trained_now_t7_exright |  |
| T+7 | all_events_full | Random Forest | trained | 2015 | 1.0 | 1129 | 886 | {0: 1361, 1: 654} | time_split_adjusted_event_date | 0.28 | 0.3961625282167043 | 0.535701225858354 | 0.3636363636363636 | 0.990228013029316 | 0.531933508311461 | 0.5258729810467333 | trained_now_t7_exright |  |
| T+7 | all_events_full | LightGBM | trained | 2015 | 1.0 | 1129 | 886 | {0: 1361, 1: 654} | time_split_adjusted_event_date | 0.12 | 0.5395033860045146 | 0.5512649575534591 | 0.3909287257019438 | 0.5895765472312704 | 0.4701298701298701 | 0.5681366840503395 | trained_now_t7_exright |  |
| T+7 | all_events_full | XGBoost | trained | 2015 | 1.0 | 1129 | 886 | {0: 1361, 1: 654} | time_split_adjusted_event_date | 0.1 | 0.417607223476298 | 0.5490483986205578 | 0.3708281829419035 | 0.977198697068404 | 0.5376344086021505 | 0.6011515980039719 | trained_now_t7_exright |  |
| T+7 | cash_dividend | Logistic Regression | trained | 176 | 0.0873449131513647 | 140 | 36 | {0: 122, 1: 54} | stratified_random_80_20 | 0.5 | 0.7222222222222222 | 0.6472727272727272 | 0.5555555555555556 | 0.4545454545454545 | 0.5 | 0.6290909090909091 | trained_now_t7_exright |  |
| T+7 | cash_dividend | Random Forest | trained | 176 | 0.0873449131513647 | 140 | 36 | {0: 122, 1: 54} | stratified_random_80_20 | 0.38 | 0.7777777777777778 | 0.7381818181818182 | 0.6363636363636364 | 0.6363636363636364 | 0.6363636363636364 | 0.7127272727272728 | trained_now_t7_exright |  |
| T+7 | cash_dividend | LightGBM | trained | 176 | 0.0873449131513647 | 140 | 36 | {0: 122, 1: 54} | stratified_random_80_20 | 0.7 | 0.8333333333333334 | 0.7527272727272727 | 0.8571428571428571 | 0.5454545454545454 | 0.6666666666666666 | 0.7272727272727273 | trained_now_t7_exright |  |
| T+7 | cash_dividend | XGBoost | trained | 176 | 0.0873449131513647 | 140 | 36 | {0: 122, 1: 54} | stratified_random_80_20 | 0.2 | 0.8333333333333334 | 0.8036363636363637 | 0.7272727272727273 | 0.7272727272727273 | 0.7272727272727273 | 0.7636363636363637 | trained_now_t7_exright |  |
| T+7 | rights_issue | Logistic Regression | trained | 165 | 0.0818858560794044 | 132 | 33 | {0: 91, 1: 74} | stratified_random_80_20 | 0.32 | 0.5757575757575758 | 0.5888888888888888 | 0.5238095238095238 | 0.7333333333333333 | 0.6111111111111112 | 0.6370370370370371 | trained_now_t7_exright |  |
| T+7 | rights_issue | Random Forest | trained | 165 | 0.0818858560794044 | 132 | 33 | {0: 91, 1: 74} | stratified_random_80_20 | 0.4 | 0.8787878787878788 | 0.8777777777777778 | 0.8666666666666667 | 0.8666666666666667 | 0.8666666666666667 | 0.8925925925925926 | trained_now_t7_exright |  |
| T+7 | rights_issue | LightGBM | trained | 165 | 0.0818858560794044 | 132 | 33 | {0: 91, 1: 74} | stratified_random_80_20 | 0.1 | 0.9393939393939394 | 0.9333333333333332 | 1.0 | 0.8666666666666667 | 0.9285714285714286 | 0.9888888888888888 | trained_now_t7_exright |  |
| T+7 | rights_issue | XGBoost | trained | 165 | 0.0818858560794044 | 132 | 33 | {0: 91, 1: 74} | stratified_random_80_20 | 0.46 | 0.9393939393939394 | 0.9333333333333332 | 1.0 | 0.8666666666666667 | 0.9285714285714286 | 0.951851851851852 | trained_now_t7_exright |  |
| T+7 | mixed_event_bearish_pretrend | Logistic Regression | trained | 256 | 0.1270471464019851 | 204 | 52 | {0: 146, 1: 110} | stratified_random_80_20 | 0.4 | 0.5576923076923077 | 0.5863636363636364 | 0.4857142857142857 | 0.7727272727272727 | 0.5964912280701754 | 0.6348484848484849 | trained_now_t7_exright |  |
| T+7 | mixed_event_bearish_pretrend | Random Forest | trained | 256 | 0.1270471464019851 | 204 | 52 | {0: 146, 1: 110} | stratified_random_80_20 | 0.54 | 0.903846153846154 | 0.8924242424242425 | 0.9473684210526316 | 0.8181818181818182 | 0.8780487804878049 | 0.9409090909090908 | trained_now_t7_exright |  |
| T+7 | mixed_event_bearish_pretrend | LightGBM | trained | 256 | 0.1270471464019851 | 204 | 52 | {0: 146, 1: 110} | stratified_random_80_20 | 0.2 | 0.9615384615384616 | 0.9666666666666668 | 0.9166666666666666 | 1.0 | 0.9565217391304348 | 0.9848484848484848 | trained_now_t7_exright |  |
| T+7 | mixed_event_bearish_pretrend | XGBoost | trained | 256 | 0.1270471464019851 | 204 | 52 | {0: 146, 1: 110} | stratified_random_80_20 | 0.24 | 0.8846153846153846 | 0.9 | 0.7857142857142857 | 1.0 | 0.88 | 0.9651515151515152 | trained_now_t7_exright |  |
| T+7 | bearish_pretrend | Logistic Regression | trained | 304 | 0.1508684863523573 | 243 | 61 | {0: 171, 1: 133} | stratified_random_80_20 | 0.2 | 0.4590163934426229 | 0.5147058823529411 | 0.45 | 1.0 | 0.6206896551724138 | 0.5206971677559913 | trained_now_t7_exright |  |
| T+7 | bearish_pretrend | Random Forest | trained | 304 | 0.1508684863523573 | 243 | 61 | {0: 171, 1: 133} | stratified_random_80_20 | 0.44 | 0.8524590163934426 | 0.8447712418300654 | 0.875 | 0.7777777777777778 | 0.8235294117647058 | 0.9074074074074072 | trained_now_t7_exright |  |
| T+7 | bearish_pretrend | LightGBM | trained | 304 | 0.1508684863523573 | 243 | 61 | {0: 171, 1: 133} | stratified_random_80_20 | 0.1 | 0.8360655737704918 | 0.8186274509803921 | 0.9473684210526316 | 0.6666666666666666 | 0.782608695652174 | 0.9596949891067538 | trained_now_t7_exright |  |
| T+7 | bearish_pretrend | XGBoost | trained | 304 | 0.1508684863523573 | 243 | 61 | {0: 171, 1: 133} | stratified_random_80_20 | 0.22 | 0.9016393442622952 | 0.8927015250544662 | 0.9565217391304348 | 0.8148148148148148 | 0.88 | 0.8660130718954248 | trained_now_t7_exright |  |

## Best Observed T+7 Row

- subset: mixed_event_bearish_pretrend
- model: LightGBM
- samples: 256
- test_rows: 52
- split: stratified_random_80_20
- accuracy: 0.9615
- F1: 0.9565
- ROC-AUC: 0.9848

## Interpretation Constraints

- The all-events T+7 rows use the main time split and remain weak, supporting the event-heterogeneity finding.
- The very high T+7 subset rows use stratified random splits because the time split did not meet the original minimum-size/class conditions.
- Test-set threshold optimization can inflate reported accuracy and F1; these subset results require locked-threshold out-of-time validation.
- Do not present 96.2% as universal T+7 accuracy. Report subset, coverage, split type, test size, and threshold-selection method.