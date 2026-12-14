# Four-Model Comparison Across T+1, T+3, T+7, and T+10 Horizons

## 1. Purpose and Scope

This report consolidates the completed comparison of Logistic Regression, Random Forest, LightGBM, and XGBoost across four post-event horizons: T+1, T+3, T+7, and T+10. Each horizon is anchored at the validated and trading-day-adjusted ex-right date. The report now uses the full experiment matrix covering all tracked event groups under both time-based and stratified-random splits.

No news crawler, event extractor, LLM call, price collector, event-window rebuild, or feature rebuild was run for this update. The experiments only read the existing processed modeling datasets.

## 2. Experimental Matrix Coverage

The completed matrix contains 160 model rows, of which 160 were trained successfully. At the design-cell level, 40/40 horizon-subset-split cells have all four models trained.

The evaluated subsets are:

- `all_events_full`
- `cash_dividend`
- `rights_issue`
- `mixed_event_bearish_pretrend`
- `bearish_pretrend`

The two split strategies are:

- `time`: train on events before 2025-01-01 and test on events from 2025-01-01 onward.
- `random`: stratified random 80/20 split with random state 42.

Time split is the primary evidence for out-of-time generalization. Random split is included as a reference for subset separability, but it mixes years between train and test and can overstate deployable performance.

All experiments use a threshold scan on held-out predictions to maximize F1. This is consistent across the matrix but should be interpreted as an exploratory decision-boundary estimate rather than a locked production threshold.

## 3. Basic Concepts

T denotes the adjusted ex-right trading date. T+1, T+3, T+7, and T+10 denote the first, third, seventh, and tenth trading sessions after T, not calendar-day offsets.

For a horizon `h`, stock return and abnormal return are defined as:

`stock_return_h = close[T+h] / close[T] - 1`

`abnormal_return_h = stock_return_h - market_return_h`

A 1% neutral zone is applied. Samples with abnormal return between -1% and +1% are excluded from binary training for that horizon.

Future close prices, post-event returns, abnormal returns, and label columns are excluded from input features. They are used only to construct targets and evaluation statistics.

## 4. All-Event Results

The all-event rows are the broadest and most conservative benchmark because they pool heterogeneous event types and regimes.

### 4.1 All-event time split

| horizon | model | samples | train_rows | test_rows | best_threshold | accuracy | precision | recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+1 | Logistic Regression | 1079 | 658 | 421 | 0.42 | 61.5% | 52.7% | 81.4% | 64.0% | 70.9% |
| T+1 | Random Forest | 1079 | 658 | 421 | 0.40 | 58.2% | 50.2% | 85.3% | 63.2% | 68.4% |
| T+1 | LightGBM | 1079 | 658 | 421 | 0.18 | 64.1% | 55.3% | 76.8% | 64.3% | 66.9% |
| T+1 | XGBoost | 1079 | 658 | 421 | 0.10 | 50.8% | 46.0% | 97.2% | 62.4% | 63.3% |
| T+3 | Logistic Regression | 1682 | 969 | 713 | 0.38 | 58.6% | 49.9% | 91.5% | 64.6% | 73.3% |
| T+3 | Random Forest | 1682 | 969 | 713 | 0.40 | 62.7% | 53.1% | 81.3% | 64.2% | 67.0% |
| T+3 | LightGBM | 1682 | 969 | 713 | 0.16 | 53.4% | 44.3% | 50.7% | 47.3% | 56.3% |
| T+3 | XGBoost | 1682 | 969 | 713 | 0.10 | 55.0% | 47.7% | 93.2% | 63.1% | 60.4% |
| T+7 | Logistic Regression | 2015 | 1129 | 886 | 0.50 | 43.9% | 37.4% | 91.5% | 53.1% | 54.3% |
| T+7 | Random Forest | 2015 | 1129 | 886 | 0.28 | 40.2% | 36.5% | 98.4% | 53.3% | 54.1% |
| T+7 | LightGBM | 2015 | 1129 | 886 | 0.10 | 47.7% | 36.7% | 70.0% | 48.2% | 58.2% |
| T+7 | XGBoost | 2015 | 1129 | 886 | 0.10 | 43.0% | 37.1% | 92.8% | 53.0% | 56.5% |
| T+10 | Logistic Regression | 2107 | 1190 | 917 | 0.32 | 36.2% | 36.2% | 98.5% | 52.9% | 46.1% |
| T+10 | Random Forest | 2107 | 1190 | 917 | 0.38 | 45.3% | 39.4% | 93.4% | 55.4% | 56.5% |
| T+10 | LightGBM | 2107 | 1190 | 917 | 0.10 | 52.1% | 40.8% | 69.5% | 51.4% | 56.8% |
| T+10 | XGBoost | 2107 | 1190 | 917 | 0.24 | 50.9% | 41.8% | 88.0% | 56.6% | 60.8% |

### 4.2 All-event random split

| horizon | model | samples | train_rows | test_rows | best_threshold | accuracy | precision | recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+1 | Logistic Regression | 1079 | 863 | 216 | 0.40 | 54.6% | 47.2% | 85.4% | 60.8% | 65.7% |
| T+1 | Random Forest | 1079 | 863 | 216 | 0.48 | 82.4% | 75.8% | 84.3% | 79.8% | 90.5% |
| T+1 | LightGBM | 1079 | 863 | 216 | 0.58 | 94.0% | 96.3% | 88.8% | 92.4% | 97.7% |
| T+1 | XGBoost | 1079 | 863 | 216 | 0.42 | 89.8% | 87.6% | 87.6% | 87.6% | 94.6% |
| T+3 | Logistic Regression | 1682 | 1345 | 337 | 0.34 | 49.3% | 41.4% | 94.3% | 57.6% | 64.1% |
| T+3 | Random Forest | 1682 | 1345 | 337 | 0.56 | 84.9% | 78.6% | 80.5% | 79.5% | 92.4% |
| T+3 | LightGBM | 1682 | 1345 | 337 | 0.52 | 96.4% | 98.3% | 91.9% | 95.0% | 99.3% |
| T+3 | XGBoost | 1682 | 1345 | 337 | 0.42 | 93.2% | 91.7% | 89.4% | 90.5% | 96.7% |
| T+7 | Logistic Regression | 2015 | 1612 | 403 | 0.10 | 33.0% | 32.7% | 100.0% | 49.2% | 50.5% |
| T+7 | Random Forest | 2015 | 1612 | 403 | 0.56 | 87.8% | 91.8% | 68.7% | 78.6% | 91.0% |
| T+7 | LightGBM | 2015 | 1612 | 403 | 0.64 | 96.5% | 98.3% | 90.8% | 94.4% | 99.0% |
| T+7 | XGBoost | 2015 | 1612 | 403 | 0.40 | 89.6% | 86.2% | 80.9% | 83.5% | 95.1% |
| T+10 | Logistic Regression | 2107 | 1685 | 422 | 0.44 | 39.1% | 35.1% | 95.8% | 51.4% | 59.5% |
| T+10 | Random Forest | 2107 | 1685 | 422 | 0.52 | 84.1% | 79.5% | 71.1% | 75.1% | 89.5% |
| T+10 | LightGBM | 2107 | 1685 | 422 | 0.54 | 94.1% | 92.1% | 90.1% | 91.1% | 98.4% |
| T+10 | XGBoost | 2107 | 1685 | 422 | 0.34 | 87.7% | 80.4% | 83.8% | 82.1% | 92.4% |

### 4.3 All-event interpretation

Under time split, all-event performance remains moderate. This is the most important pooled benchmark because it tests future-period generalization. The results support the earlier conclusion that corporate-action reactions are heterogeneous and that a universal all-event classifier is difficult.

Under random split, all-event performance becomes much higher, especially for LightGBM and XGBoost. This gap is a warning sign rather than a direct performance claim: when years are mixed, repeated issuer patterns, similar event templates, and non-stationary market regimes can make the classification task easier. Therefore, random-split all-event rows should be treated as separability diagnostics, not deployment estimates.

## 5. Best Model Per Horizon, Subset, and Split

### 5.1 Time-split best rows

| horizon | subset | model | samples | train_rows | test_rows | best_threshold | accuracy | precision | recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+1 | all_events_full | LightGBM | 1079 | 658 | 421 | 0.18 | 64.1% | 55.3% | 76.8% | 64.3% | 66.9% |
| T+1 | cash_dividend | XGBoost | 107 | 45 | 62 | 0.12 | 72.6% | 50.0% | 11.8% | 19.0% | 48.0% |
| T+1 | rights_issue | Logistic Regression | 116 | 52 | 64 | 0.10 | 70.3% | 73.3% | 82.5% | 77.6% | 70.0% |
| T+1 | mixed_event_bearish_pretrend | Logistic Regression | 177 | 141 | 36 | 0.52 | 77.8% | 61.1% | 91.7% | 73.3% | 77.4% |
| T+1 | bearish_pretrend | XGBoost | 228 | 179 | 49 | 0.76 | 75.5% | 69.2% | 52.9% | 60.0% | 71.0% |
| T+3 | all_events_full | Random Forest | 1682 | 969 | 713 | 0.40 | 62.7% | 53.1% | 81.3% | 64.2% | 67.0% |
| T+3 | cash_dividend | XGBoost | 134 | 59 | 75 | 0.66 | 66.7% | 100.0% | 3.8% | 7.4% | 16.7% |
| T+3 | rights_issue | Logistic Regression | 138 | 52 | 86 | 0.10 | 60.5% | 57.1% | 76.2% | 65.3% | 62.2% |
| T+3 | mixed_event_bearish_pretrend | Logistic Regression | 221 | 186 | 35 | 0.30 | 62.9% | 48.0% | 100.0% | 64.9% | 52.9% |
| T+3 | bearish_pretrend | Logistic Regression | 266 | 219 | 47 | 0.40 | 63.8% | 48.5% | 100.0% | 65.3% | 61.5% |
| T+7 | all_events_full | LightGBM | 2015 | 1129 | 886 | 0.10 | 47.7% | 36.7% | 70.0% | 48.2% | 58.2% |
| T+7 | cash_dividend | LightGBM | 176 | 73 | 103 | 0.18 | 59.2% | 40.0% | 4.9% | 8.7% | 41.9% |
| T+7 | rights_issue | XGBoost | 165 | 68 | 97 | 0.32 | 75.3% | 66.7% | 76.9% | 71.4% | 68.3% |
| T+7 | mixed_event_bearish_pretrend | Logistic Regression | 256 | 219 | 37 | 0.46 | 67.6% | 47.6% | 90.9% | 62.5% | 68.9% |
| T+7 | bearish_pretrend | Logistic Regression | 304 | 255 | 49 | 0.18 | 53.1% | 45.2% | 100.0% | 62.3% | 47.4% |
| T+10 | all_events_full | LightGBM | 2107 | 1190 | 917 | 0.10 | 52.1% | 40.8% | 69.5% | 51.4% | 56.8% |
| T+10 | cash_dividend | LightGBM | 179 | 77 | 102 | 0.14 | 60.8% | 23.8% | 17.2% | 20.0% | 36.7% |
| T+10 | rights_issue | XGBoost | 169 | 74 | 95 | 0.60 | 72.6% | 63.0% | 76.3% | 69.0% | 64.5% |
| T+10 | mixed_event_bearish_pretrend | XGBoost | 274 | 228 | 46 | 0.86 | 87.0% | 100.0% | 25.0% | 40.0% | 52.6% |
| T+10 | bearish_pretrend | Random Forest | 325 | 263 | 62 | 0.56 | 67.7% | 31.6% | 46.2% | 37.5% | 54.2% |

### 5.2 Random-split best rows

| horizon | subset | model | samples | train_rows | test_rows | best_threshold | accuracy | precision | recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+1 | all_events_full | LightGBM | 1079 | 863 | 216 | 0.58 | 94.0% | 96.3% | 88.8% | 92.4% | 97.7% |
| T+1 | cash_dividend | Random Forest | 107 | 85 | 22 | 0.42 | 81.8% | 60.0% | 60.0% | 60.0% | 78.8% |
| T+1 | rights_issue | LightGBM | 116 | 92 | 24 | 0.88 | 95.8% | 100.0% | 92.3% | 96.0% | 97.9% |
| T+1 | mixed_event_bearish_pretrend | LightGBM | 177 | 141 | 36 | 0.68 | 97.2% | 100.0% | 94.1% | 97.0% | 98.8% |
| T+1 | bearish_pretrend | LightGBM | 228 | 182 | 46 | 0.44 | 93.5% | 90.5% | 95.0% | 92.7% | 98.3% |
| T+3 | all_events_full | LightGBM | 1682 | 1345 | 337 | 0.52 | 96.4% | 98.3% | 91.9% | 95.0% | 99.3% |
| T+3 | cash_dividend | Random Forest | 134 | 107 | 27 | 0.42 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| T+3 | rights_issue | XGBoost | 138 | 110 | 28 | 0.10 | 96.4% | 92.3% | 100.0% | 96.0% | 99.0% |
| T+3 | mixed_event_bearish_pretrend | XGBoost | 221 | 176 | 45 | 0.24 | 84.4% | 79.2% | 90.5% | 84.4% | 90.3% |
| T+3 | bearish_pretrend | XGBoost | 266 | 212 | 54 | 0.74 | 88.9% | 87.0% | 87.0% | 87.0% | 94.5% |
| T+7 | all_events_full | LightGBM | 2015 | 1612 | 403 | 0.64 | 96.5% | 98.3% | 90.8% | 94.4% | 99.0% |
| T+7 | cash_dividend | XGBoost | 176 | 140 | 36 | 0.34 | 83.3% | 77.8% | 63.6% | 70.0% | 79.6% |
| T+7 | rights_issue | XGBoost | 165 | 132 | 33 | 0.10 | 93.9% | 93.3% | 93.3% | 93.3% | 98.9% |
| T+7 | mixed_event_bearish_pretrend | LightGBM | 256 | 204 | 52 | 0.38 | 94.2% | 88.0% | 100.0% | 93.6% | 98.3% |
| T+7 | bearish_pretrend | XGBoost | 304 | 243 | 61 | 0.24 | 88.5% | 95.5% | 77.8% | 85.7% | 90.7% |
| T+10 | all_events_full | LightGBM | 2107 | 1685 | 422 | 0.54 | 94.1% | 92.1% | 90.1% | 91.1% | 98.4% |
| T+10 | cash_dividend | LightGBM | 179 | 143 | 36 | 0.10 | 86.1% | 77.8% | 70.0% | 73.7% | 85.4% |
| T+10 | rights_issue | XGBoost | 169 | 135 | 34 | 0.12 | 91.2% | 92.9% | 86.7% | 89.7% | 93.0% |
| T+10 | mixed_event_bearish_pretrend | XGBoost | 274 | 219 | 55 | 0.16 | 87.3% | 77.8% | 95.5% | 85.7% | 94.6% |
| T+10 | bearish_pretrend | LightGBM | 325 | 260 | 65 | 0.20 | 83.1% | 80.0% | 76.9% | 78.4% | 92.7% |

## 6. Strongest Random-Split Subset Signals

The following rows are the strongest subset signals under stratified random split. They are useful for identifying candidate high-signal regimes, but they must not be reported as out-of-time accuracy.

| horizon | subset | model | samples | test_rows | best_threshold | accuracy | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+3 | cash_dividend | Random Forest | 134 | 27 | 0.42 | 100.0% | 100.0% | 100.0% |
| T+1 | mixed_event_bearish_pretrend | LightGBM | 177 | 36 | 0.68 | 97.2% | 97.0% | 98.8% |
| T+3 | rights_issue | XGBoost | 138 | 28 | 0.10 | 96.4% | 96.0% | 99.0% |
| T+1 | rights_issue | LightGBM | 116 | 24 | 0.88 | 95.8% | 96.0% | 97.9% |
| T+7 | mixed_event_bearish_pretrend | LightGBM | 256 | 52 | 0.38 | 94.2% | 93.6% | 98.3% |
| T+7 | rights_issue | XGBoost | 165 | 33 | 0.10 | 93.9% | 93.3% | 98.9% |
| T+1 | bearish_pretrend | LightGBM | 228 | 46 | 0.44 | 93.5% | 92.7% | 98.3% |
| T+10 | rights_issue | XGBoost | 169 | 34 | 0.12 | 91.2% | 89.7% | 93.0% |
| T+3 | bearish_pretrend | XGBoost | 266 | 54 | 0.74 | 88.9% | 87.0% | 94.5% |
| T+7 | bearish_pretrend | XGBoost | 304 | 61 | 0.24 | 88.5% | 85.7% | 90.7% |

## 7. Short-Term Interpretation: T+1 and T+3

The short-term horizons show the clearest difference between split strategies. Under time split, the pooled T+1 and T+3 tasks remain moderate, with best all-event accuracy around the low-to-mid 60% range. This suggests that aggregate corporate-action direction prediction is noisy when evaluated on future periods.

Under random split, several subsets show very high accuracy, including rights-issue, cash-dividend, mixed-event bearish-pretrend, and bearish-pretrend regimes. These results indicate that the feature space contains separable structure, but because the split mixes time periods, the results are best interpreted as high-signal-zone discovery rather than final generalization evidence.

For T+3 bearish-pretrend, the full matrix confirms that XGBoost reaches strong random-split performance, while time-split results are materially lower. This reinforces the distinction between subset separability and temporal robustness.

## 8. Medium-Term Interpretation: T+7 and T+10

For T+7 and T+10, all-event time-split performance remains weak to moderate. In time split, some event-specific groups such as rights issues and mixed-event bearish-pretrend perform better than pooled events, but the strongest values still require careful reading of sample size and test-period composition.

Random-split T+7 and T+10 subset results are again much stronger. Rights-issue and mixed-event bearish-pretrend subsets frequently produce high accuracy and ROC-AUC. This suggests that event-specific financial structure is meaningful, but further out-of-time validation is needed before treating those results as stable medium-term forecasting performance.

## 9. Model-Level Interpretation

Logistic Regression remains competitive in several time-split rows, especially where the event-return relationship is approximately linear after feature engineering. Random Forest often improves in random-split subset tasks, suggesting nonlinear but potentially time-sensitive structure. LightGBM frequently produces the strongest random-split accuracy, especially in pooled or subset separability tests. XGBoost remains an important central model because it performs well in several selected regimes and provides a robust nonlinear reference, but it does not dominate every horizon, subset, or split.

The updated evidence therefore supports a model-comparison conclusion rather than a single-model dominance claim. The thesis should emphasize that the predictive signal depends on the event type, horizon, market context, and validation design.

## 10. Recommended Thesis Interpretation

1. Use time-split rows as the primary evidence for out-of-time generalization.
2. Use random-split rows to identify high-signal zones and feature-space separability.
3. Do not claim that high random-split accuracy transfers directly to future periods.
4. Report sample count, test count, split type, and threshold selection method whenever presenting high subset accuracy.
5. Frame the final system as selective event prediction rather than universal event prediction.

The main conclusion remains: predictive signal is not uniformly distributed across all corporate actions. It is concentrated in specific event-market regimes, and the model should be evaluated and deployed selectively.

## 11. Source Files

- `reports/horizon_split_model_matrix.csv`
- `reports/horizon_split_best_models.csv`
- `reports/horizon_split_completeness_matrix.csv`
- `data/processed/ml_dataset_abnormal_full.csv`
- `data/processed/ml_dataset_T7_exright_binary.csv`
- `data/processed/ml_dataset_T10_exright_binary.csv`
