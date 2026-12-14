# T+10 Versus Existing Horizon Comparison

The existing final rows are the selected short-term results already used in the thesis pipeline.
The T+10 rows are the best model per subset from the ex-right anchored T+10 experiment.
The T+10 branch is an additional medium-term robustness experiment, not a replacement for the main result.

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