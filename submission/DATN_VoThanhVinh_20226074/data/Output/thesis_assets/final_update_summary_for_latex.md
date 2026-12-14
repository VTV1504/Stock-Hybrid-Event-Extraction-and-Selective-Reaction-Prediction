# Final Update Summary for LaTeX

## Baselines Completed

- Logistic Regression: completed.
- Random Forest: completed.
- LightGBM: completed.
- XGBoost: retrained on the same 1682-sample dataset and split as the baseline models; also trained in the T+10 branch.

## Baseline Versus XGBoost

| model | status | samples | coverage | accuracy | precision | recall | F1 | ROC-AUC | split_method | reason | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | trained | 1682 | 1.0 | 0.6577840112201964 | 0.5592417061611374 | 0.8027210884353742 | 0.659217877094972 | 0.7092607926225384 | time_split_adjusted_event_date |  | trained_now_same_dataset_split |
| Random Forest | trained | 1682 | 1.0 | 0.6311360448807855 | 0.5567765567765568 | 0.5170068027210885 | 0.5361552028218695 | 0.6756043706265322 | time_split_adjusted_event_date |  | trained_now_same_dataset_split |
| LightGBM | trained | 1682 | 1.0 | 0.603085553997195 | 0.5426356589147286 | 0.238095238095238 | 0.3309692671394799 | 0.5651940967317715 | time_split_adjusted_event_date |  | trained_now_same_dataset_split |
| XGBoost | trained | 1682 | 1.0 | 0.5876577840112202 | 0.5 | 0.2006802721088435 | 0.2864077669902912 | 0.6480241261182278 | time_split_adjusted_event_date |  | trained_now_same_dataset_split |

Interpretation: the baseline table is included for fair comparison on the same final abnormal-return dataset. The result should be reported without claiming that XGBoost dominates every all-event baseline. The central thesis claim remains selective prediction: stronger performance appears after conditioning on event regimes.

## Baseline Subset Comparison

| subset | model | status | samples | coverage | split_method | train_rows | test_rows | label_distribution | confusion_matrix | accuracy | precision | recall | F1 | ROC-AUC | reason | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_events_full | Logistic Regression | trained | 1682 | 1.0 | time_split_adjusted_event_date | 969 | 713 | 0:1067; 1:615 | [[233, 186], [58, 236]] | 0.6577840112201964 | 0.5592417061611374 | 0.8027210884353742 | 0.659217877094972 | 0.7092607926225384 |  | trained_now_same_dataset_split |
| all_events_full | Random Forest | trained | 1682 | 1.0 | time_split_adjusted_event_date | 969 | 713 | 0:1067; 1:615 | [[298, 121], [142, 152]] | 0.6311360448807855 | 0.5567765567765568 | 0.5170068027210885 | 0.5361552028218695 | 0.6756043706265322 |  | trained_now_same_dataset_split |
| all_events_full | LightGBM | trained | 1682 | 1.0 | time_split_adjusted_event_date | 969 | 713 | 0:1067; 1:615 | [[360, 59], [224, 70]] | 0.603085553997195 | 0.5426356589147286 | 0.238095238095238 | 0.3309692671394799 | 0.5651940967317715 |  | trained_now_same_dataset_split |
| all_events_full | XGBoost | trained | 1682 | 1.0 | time_split_adjusted_event_date | 969 | 713 | 0:1067; 1:615 | [[360, 59], [235, 59]] | 0.5876577840112202 | 0.5 | 0.2006802721088435 | 0.2864077669902912 | 0.6480241261182278 |  | trained_now_same_dataset_split |
| cash_dividend | Logistic Regression | trained | 134 | 0.079667063020214 | reference_stratified_random_80_20 | 107 | 27 | 0:99; 1:35 | [[19, 1], [1, 6]] | 0.925925925925926 | 0.8571428571428571 | 0.8571428571428571 | 0.8571428571428571 | 0.9142857142857144 |  | trained_now_same_dataset_split |
| cash_dividend | Random Forest | trained | 134 | 0.079667063020214 | reference_stratified_random_80_20 | 107 | 27 | 0:99; 1:35 | [[20, 0], [0, 7]] | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |  | trained_now_same_dataset_split |
| cash_dividend | LightGBM | trained | 134 | 0.079667063020214 | reference_stratified_random_80_20 | 107 | 27 | 0:99; 1:35 | [[19, 1], [2, 5]] | 0.8888888888888888 | 0.8333333333333334 | 0.7142857142857143 | 0.7692307692307693 | 0.95 |  | trained_now_same_dataset_split |
| cash_dividend | XGBoost | trained | 134 | 0.079667063020214 | reference_stratified_random_80_20 | 107 | 27 | 0:99; 1:35 | [[20, 0], [2, 5]] | 0.925925925925926 | 1.0 | 0.7142857142857143 | 0.8333333333333334 | 0.9857142857142857 |  | trained_now_same_dataset_split |
| rights_issue | Logistic Regression | trained | 138 | 0.0820451843043995 | time_split_adjusted_event_date | 52 | 86 | 0:78; 1:60 | [[21, 23], [11, 31]] | 0.6046511627906976 | 0.5740740740740741 | 0.7380952380952381 | 0.6458333333333334 | 0.6287878787878788 |  | trained_now_same_dataset_split |
| rights_issue | Random Forest | trained | 138 | 0.0820451843043995 | time_split_adjusted_event_date | 52 | 86 | 0:78; 1:60 | [[12, 32], [7, 35]] | 0.5465116279069767 | 0.5223880597014925 | 0.8333333333333334 | 0.6422018348623854 | 0.3874458874458875 |  | trained_now_same_dataset_split |
| rights_issue | LightGBM | trained | 138 | 0.0820451843043995 | time_split_adjusted_event_date | 52 | 86 | 0:78; 1:60 | [[22, 22], [37, 5]] | 0.313953488372093 | 0.1851851851851851 | 0.119047619047619 | 0.144927536231884 | 0.1731601731601731 |  | trained_now_same_dataset_split |
| rights_issue | XGBoost | trained | 138 | 0.0820451843043995 | time_split_adjusted_event_date | 52 | 86 | 0:78; 1:60 | [[26, 18], [41, 1]] | 0.313953488372093 | 0.0526315789473684 | 0.0238095238095238 | 0.0327868852459016 | 0.3866341991341992 |  | trained_now_same_dataset_split |
| mixed_event_bearish_pretrend | Logistic Regression | trained | 221 | 0.1313912009512485 | time_split_adjusted_event_date | 186 | 35 | 0:120; 1:101 | [[3, 20], [3, 9]] | 0.3428571428571428 | 0.3103448275862069 | 0.75 | 0.4390243902439024 | 0.394927536231884 |  | trained_now_same_dataset_split |
| mixed_event_bearish_pretrend | Random Forest | trained | 221 | 0.1313912009512485 | time_split_adjusted_event_date | 186 | 35 | 0:120; 1:101 | [[7, 16], [10, 2]] | 0.2571428571428571 | 0.1111111111111111 | 0.1666666666666666 | 0.1333333333333333 | 0.2644927536231884 |  | trained_now_same_dataset_split |
| mixed_event_bearish_pretrend | LightGBM | trained | 221 | 0.1313912009512485 | time_split_adjusted_event_date | 186 | 35 | 0:120; 1:101 | [[13, 10], [10, 2]] | 0.4285714285714285 | 0.1666666666666666 | 0.1666666666666666 | 0.1666666666666666 | 0.2644927536231883 |  | trained_now_same_dataset_split |
| mixed_event_bearish_pretrend | XGBoost | trained | 221 | 0.1313912009512485 | time_split_adjusted_event_date | 186 | 35 | 0:120; 1:101 | [[11, 12], [10, 2]] | 0.3714285714285714 | 0.1428571428571428 | 0.1666666666666666 | 0.1538461538461538 | 0.2826086956521739 |  | trained_now_same_dataset_split |
| bearish_pretrend | Logistic Regression | trained | 266 | 0.1581450653983353 | time_split_adjusted_event_date | 219 | 47 | 0:152; 1:114 | [[8, 23], [4, 12]] | 0.425531914893617 | 0.3428571428571428 | 0.75 | 0.4705882352941176 | 0.4213709677419355 |  | trained_now_same_dataset_split |
| bearish_pretrend | Random Forest | trained | 266 | 0.1581450653983353 | time_split_adjusted_event_date | 219 | 47 | 0:152; 1:114 | [[14, 17], [11, 5]] | 0.4042553191489361 | 0.2272727272727272 | 0.3125 | 0.2631578947368421 | 0.3991935483870967 |  | trained_now_same_dataset_split |
| bearish_pretrend | LightGBM | trained | 266 | 0.1581450653983353 | time_split_adjusted_event_date | 219 | 47 | 0:152; 1:114 | [[14, 17], [11, 5]] | 0.4042553191489361 | 0.2272727272727272 | 0.3125 | 0.2631578947368421 | 0.344758064516129 |  | trained_now_same_dataset_split |
| bearish_pretrend | XGBoost | trained | 266 | 0.1581450653983353 | time_split_adjusted_event_date | 219 | 47 | 0:152; 1:114 | [[19, 12], [9, 7]] | 0.5531914893617021 | 0.3684210526315789 | 0.4375 | 0.4 | 0.5141129032258065 |  | trained_now_same_dataset_split |

## T+10 Dataset

# T+10 Ex-Right Dataset Report

- input: `data/processed/ml_dataset_abnormal_full.csv`
- anchor: first validated ex-right trading date (`adjusted_event_date`)
- neutral_threshold: `0.01`
- full_rows: 2398
- binary_rows: 2107
- neutral_rows: 291
- label_distribution: {0: 1399, 1: 708}
- abnormal_return_T10_min: -0.280517
- abnormal_return_T10_median: -0.020002
- abnormal_return_T10_max: 0.770255

No news crawling, LLM extraction, price crawling, or event-window rebuild was performed.

## Best T+10 Result

- subset: rights_issue
- model: Logistic Regression
- samples: 169
- accuracy: 0.7789
- F1: 0.7342
- ROC-AUC: 0.7599
- threshold: 0.38

## T+10 Versus Existing Horizon

| group | horizon | model | samples | accuracy | F1 | ROC-AUC | interpretation_note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all_events_full | current_short_term_selected | XGBoost | 1682 | 0.5624123422159888 | 0.625 | 0.5984162161284562 | Baseline pooled prediction; noisy due to event heterogeneity. |
| mixed_event | current_short_term_selected | XGBoost | 825 | 0.6715328467153284 | 0.628099173553719 | 0.6865906084656085 | Best event-type-level model, useful but weaker than bearish_pretrend. |
| bearish_pretrend | current_short_term_selected | XGBoost | 194 | 0.7948717948717948 | 0.75 | 0.8722826086956522 | Strongest candidate high-signal zone; do not overclaim because yearly folds are thin. |
| bullish_pretrend | current_short_term_selected | XGBoost | 320 | 0.69 | 0.4150943396226415 | 0.6600291403593977 | Candidate subset; requires more out-of-time validation. |
| dividend_yield_top25 | current_short_term_selected | XGBoost | 200 | 0.6060606060606061 | 0.4935064935064935 | 0.6535714285714285 | Candidate subset; requires more out-of-time validation. |
| market_regime=bullish | current_short_term_selected | XGBoost | 451 | 0.6298342541436464 | 0.7471698113207547 | 0.5100132625994694 | Candidate subset; requires more out-of-time validation. |
| all_events_full | T+10 | LightGBM | 2107 | 0.4765539803707743 | 0.4606741573033708 | 0.5368884871765902 | Best T+10 model for all_events_full: LightGBM. |
| bearish_pretrend | T+10 | XGBoost | 325 | 0.5161290322580645 | 0.4230769230769231 | 0.5306122448979592 | Best T+10 model for bearish_pretrend: XGBoost. |
| cash_dividend | T+10 | LightGBM | 179 | 0.6372549019607843 | 0.2127659574468085 | 0.3623051487954652 | Best T+10 model for cash_dividend: LightGBM. |
| mixed_event_bearish_pretrend | T+10 | Logistic Regression | 274 | 0.7608695652173914 | 0.3529411764705882 | 0.4967105263157895 | Best T+10 model for mixed_event_bearish_pretrend: Logistic Regression. |
| rights_issue | T+10 | Logistic Regression | 169 | 0.7789473684210526 | 0.7341772151898734 | 0.7599261311172669 | Best T+10 model for rights_issue: Logistic Regression. |

T+10 is an additional medium-term experiment. It does not replace the main selective short-term result. The strongest T+10 result appears in a smaller event-specific subset and should be interpreted as exploratory.

## How to Report the Updated Baseline Result

- In the fair all-event comparison, Logistic Regression has the highest accuracy/ROC-AUC among the four models.
- XGBoost retrained on the same 1682 samples does not dominate the pooled all-event task.
- This does not invalidate the XGBoost-based selective evaluation, because `final_evaluation_table.csv` reports event-regime-conditioned results.
- State clearly that all-event directional prediction is noisy, while selective/event-regime prediction remains the main contribution.
- Avoid saying `XGBoost is always best`; instead say `XGBoost remains the central nonlinear model for selective/event-specific experiments, while baseline comparison reveals that the pooled task is not model-dominated`.

## Citation Work Needed

- Use `reports/thesis_assets/citation_source_guide.md` to collect references for Chapter 2 and the methodology/evaluation sections.
- Minimum required citation groups: event study methodology, abnormal return/CAR, corporate action price effects, Vietnamese market context, XGBoost/LightGBM/tabular ML, time-series evaluation, and LLM-assisted information extraction.
- Prefer peer-reviewed papers and official market documentation; use blogs only for implementation notes, not thesis claims.

## LaTeX TODOs

- Replace Table 6.2 Baseline Model Comparison with `reports/thesis_assets/table_baseline_model_comparison.csv`.
- Add subset baseline comparison using `reports/thesis_assets/table_baseline_subset_comparison.csv`.
- Add a Chapter 6 subsection titled `Medium-Term Ex-Right Anchored T+10 Experiment`.
- Add `reports/thesis_assets/table_t10_exright_model_results.csv` and `reports/thesis_assets/table_horizon_comparison.csv`.
- Mention in Chapter 7 that T+10 is a useful extension but not the primary selected signal.