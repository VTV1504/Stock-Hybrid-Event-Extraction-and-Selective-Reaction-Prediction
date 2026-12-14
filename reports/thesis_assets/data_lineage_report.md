# Data Lineage Report

## Source Files

| file | status | reason | timestamp | size_bytes | source |
| --- | --- | --- | --- | --- | --- |
| data\raw\price_data.csv | USED | passes final real-data filters | 2026-05-21T07:23:15.781993628 | 13878389 | real price data |
| data\processed\event_windows.csv | USED | passes final real-data filters | 2026-05-21T07:23:44.795552254 | 4058222 | processed data |
| data\processed\ml_dataset_abnormal_full.csv | USED | passes final real-data filters | 2026-05-22T00:34:45.038789749 | 5784539 | final ML dataset |
| data\processed\ml_dataset_abnormal_binary.csv | USED | passes final real-data filters | 2026-05-22T00:34:45.210380793 | 3957866 | final ML dataset |
| reports\final_evaluation_table.csv | USED | passes final real-data filters | 2026-05-31T01:30:16.540685654 | 1518 | final report |
| reports\event_specific_model_results.csv | USED | passes final real-data filters | 2026-05-31T02:08:27.447589397 | 971 | final report |
| reports\high_signal_subset_validation.csv | USED | passes final real-data filters | 2026-05-22T01:05:36.496954679 | 2876 | final report |

## Generated Assets

| name | asset_type | chapter | description | source | status |
| --- | --- | --- | --- | --- | --- |
| table_dataset_overview.csv | table | Chapter 3/5 | Final dataset overview | data/processed, data/raw, reports/final outputs | OK |
| table_dataset_overview.md | table | Chapter 3/5 | Final dataset overview | data/processed, data/raw, reports/final outputs | OK |
| table_event_type_distribution.csv | table | Chapter 5 | Event type distribution | data/processed/ml_dataset_abnormal_full.csv | OK |
| table_event_type_distribution.md | table | Chapter 5 | Event type distribution | data/processed/ml_dataset_abnormal_full.csv | OK |
| chart_event_type_distribution.png | chart | Chapter 5 | Event type distribution | data/processed/ml_dataset_abnormal_full.csv | OK |
| chart_price_source_distribution.png | chart | Chapter 5 | Price source distribution | data/raw/price_data.csv | OK |
| chart_label_distribution.png | chart | Chapter 5 | Binary label distribution | data/processed/ml_dataset_abnormal_binary.csv | OK |
| table_event_year_distribution.csv | table | Chapter 5 | Event year distribution | data/processed/ml_dataset_abnormal_full.csv | OK |
| table_event_year_distribution.md | table | Chapter 5 | Event year distribution | data/processed/ml_dataset_abnormal_full.csv | OK |
| chart_event_year_distribution.png | chart | Chapter 5 | Event year distribution | data/processed/ml_dataset_abnormal_full.csv | OK |
| table_extraction_quality.csv | table | Chapter 4/5 | Extraction quality summary | data/processed/extracted_events_validated.csv | OK |
| table_extraction_quality.md | table | Chapter 4/5 | Extraction quality summary | data/processed/extracted_events_validated.csv | OK |
| table_price_realism.csv | table | Chapter 5 | Price realism summary | data/raw/price_data.csv | OK |
| table_price_realism.md | table | Chapter 5 | Price realism summary | data/raw/price_data.csv | OK |
| table_event_window_summary.csv | table | Chapter 5 | Event-window construction summary | data/processed/event_windows.csv | OK |
| table_event_window_summary.md | table | Chapter 5 | Event-window construction summary | data/processed/event_windows.csv | OK |
| table_final_model_comparison.csv | table | Chapter 6 | Overall and event-specific model comparison | reports/final_evaluation_table.csv; reports/event_specific_model_results.csv | OK |
| table_final_model_comparison.md | table | Chapter 6 | Overall and event-specific model comparison | reports/final_evaluation_table.csv; reports/event_specific_model_results.csv | OK |
| chart_model_accuracy_comparison.png | chart | Chapter 6 | Model accuracy comparison | reports/final_evaluation_table.csv; reports/event_specific_model_results.csv | OK |
| chart_roc_auc_comparison.png | chart | Chapter 6 | ROC-AUC comparison | reports/final_evaluation_table.csv; reports/event_specific_model_results.csv | OK |
| chart_coverage_vs_accuracy.png | chart | Chapter 6 | Coverage vs accuracy | reports/final_evaluation_table.csv; reports/event_specific_model_results.csv | OK |
| chart_coverage_vs_roc_auc.png | chart | Chapter 6 | Coverage vs ROC-AUC | reports/final_evaluation_table.csv; reports/event_specific_model_results.csv | OK |
| table_event_specific_models.csv | table | Chapter 6 | Event-specific model results | reports/event_specific_model_results.csv | OK |
| table_event_specific_models.md | table | Chapter 6 | Event-specific model results | reports/event_specific_model_results.csv | OK |
| chart_event_specific_accuracy.png | chart | Chapter 6 | Event-specific model accuracy | reports/event_specific_model_results.csv | OK |
| table_insufficient_sample_groups.csv | table | Chapter 6 | Insufficient-sample groups | reports/event_specific_model_results.csv | OK |
| table_insufficient_sample_groups.md | table | Chapter 6 | Insufficient-sample groups | reports/event_specific_model_results.csv | OK |
| table_event_reaction_by_type.csv | table | Chapter 6 | Event reaction by event type | reports/event_type_reaction_analysis.csv | OK |
| table_event_reaction_by_type.md | table | Chapter 6 | Event reaction by event type | reports/event_type_reaction_analysis.csv | OK |
| chart_event_reaction_abnormal_return_1d.png | chart | Chapter 6 | Average 1d abnormal return by event type | reports/event_type_reaction_analysis.csv | OK |
| chart_event_type_win_rate.png | chart | Chapter 6 | 3d win rate by event type | reports/event_type_reaction_analysis.csv | OK |
| table_reaction_by_market_context.csv | table | Chapter 6 | Reaction by market context | reports/reaction_analysis_by_market_context.csv | OK |
| table_reaction_by_market_context.md | table | Chapter 6 | Reaction by market context | reports/reaction_analysis_by_market_context.csv | OK |
| chart_market_context_reaction.png | chart | Chapter 6 | Market-context reaction | reports/reaction_analysis_by_market_context.csv | OK |
| table_top_feature_importance.csv | table | Chapter 6 | Top XGBoost feature importance | reports/xgboost_feature_importance.csv | OK |
| table_top_feature_importance.md | table | Chapter 6 | Top XGBoost feature importance | reports/xgboost_feature_importance.csv | OK |
| chart_top20_feature_importance.png | chart | Chapter 6 | Top 20 feature importance | reports/xgboost_feature_importance.csv | OK |
| table_event_specific_feature_importance.csv | table | Chapter 6 | Event-specific feature importance | reports/event_specific_feature_importance.csv | OK |
| table_event_specific_feature_importance.md | table | Chapter 6 | Event-specific feature importance | reports/event_specific_feature_importance.csv | OK |
| chart_event_specific_feature_importance.png | chart | Chapter 6 | Event-specific feature importance | reports/event_specific_feature_importance.csv | OK |
| table_high_signal_subset_validation.csv | table | Chapter 6 | High-signal subset validation | reports/high_signal_subset_validation.csv | OK |
| table_high_signal_subset_validation.md | table | Chapter 6 | High-signal subset validation | reports/high_signal_subset_validation.csv | OK |
| table_bearish_pretrend_robustness.csv | table | Chapter 6 | Bearish pretrend/yearly robustness | reports/high_signal_yearly_stability.csv | OK |
| table_bearish_pretrend_robustness.md | table | Chapter 6 | Bearish pretrend/yearly robustness | reports/high_signal_yearly_stability.csv | OK |
| table_bootstrap_confidence_intervals.csv | table | Chapter 6 | Confidence interval summary | reports/bearish_pretrend_final_validation.md | OK |
| table_bootstrap_confidence_intervals.md | table | Chapter 6 | Confidence interval summary | reports/bearish_pretrend_final_validation.md | OK |
| table_leakage_check_summary.md | table | Chapter 6 | Leakage check summary | reports/*leakage*.md | OK |
| final_findings_for_chapter6.md | table | Chapter 6 | Final findings narrative | reports/final_*; reports/event_specific_* | OK |
| diagram_specs.md | table | Chapter 4/6 | Diagram specifications | methodology and final reports | OK |