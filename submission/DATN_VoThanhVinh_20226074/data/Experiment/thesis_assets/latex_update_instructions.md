# LaTeX Update Instructions

Do not rewrite the whole thesis. Update only the sections that still contain baseline/T+10 TODOs.

## Files to edit

- `chapters/chapter5_experimental_setup.tex` or the corresponding Chapter 5 file in `thesis_report/`.
- `chapters/chapter6_results_and_discussion.tex` or the corresponding Chapter 6 file in `thesis_report/`.
- `chapters/chapter7_conclusion.tex` only if the T+10 result is discussed in future work or limitations.

## Replace TODO baseline table

- Use `reports/thesis_assets/table_baseline_model_comparison.csv`.
- Include `reports/thesis_assets/chart_baseline_model_comparison_accuracy.png`.
- Include `reports/thesis_assets/chart_baseline_model_comparison_roc_auc.png` if ROC-AUC comparison is discussed.
- Important: this table now retrains XGBoost on the same 1682-sample dataset and `time_split_adjusted_event_date` split as Logistic Regression, Random Forest, and LightGBM.
- Interpretation to write: Logistic Regression performs best in the fair pooled all-event baseline, while XGBoost is not dominant on the noisy pooled task.
- Do not remove the selective XGBoost result; explain it separately as event-regime-conditioned evaluation.

## Add subset baseline comparison

- Use `reports/thesis_assets/table_baseline_subset_comparison.csv`.
- Figure: `reports/thesis_assets/chart_baseline_subset_accuracy.png`.
- State that subset-level comparisons are exploratory and sample-size dependent.

## Add Medium-Term Ex-Right Anchored T+10 Experiment

- Suggested title: `Medium-Term Ex-Right Anchored T+10 Experiment`.
- Dataset table: `reports/thesis_assets/table_t10_exright_model_results.csv`.
- Figures: `chart_t10_exright_accuracy.png`, `chart_t10_exright_roc_auc.png`.
- Horizon comparison: `reports/thesis_assets/table_horizon_comparison.csv` and `chart_horizon_comparison_accuracy.png`.

## Interpretation constraints

- Do not claim that T+10 universally improves performance.
- Do not claim that every event can be predicted reliably.
- Do not claim that retrained XGBoost is the best model in the all-event baseline table.
- Keep the main claim as selective prediction: strong signal is concentrated in specific event regimes.
- Mention that T+10 is a lecturer-suggested robustness/extension experiment anchored at the first validated ex-right trading date.

## Citation update checklist

- Add a short literature paragraph before the baseline table explaining why tree-based and linear baselines are compared on tabular financial event features.
- Add citations for event-study methodology and abnormal-return labeling in Chapter 2 or Chapter 3.
- Add citations for corporate action/ex-dividend reaction studies before discussing ex-right anchored labels.
- Add citations for XGBoost and LightGBM in the model setup section.
- Add citations for time-based splitting or walk-forward validation when discussing train/test design.
- Use `reports/thesis_assets/citation_source_guide.md` for concrete search queries and source selection rules.

## Add T+1 Rights-Issue Baseline Replication

- Use `reports/thesis_assets/table_t1_rights_issue_baseline_results.csv`.
- Figures: `chart_t1_rights_issue_accuracy.png` and `chart_t1_rights_issue_roc_auc.png`.
- State that the setup contains 116 binary samples and uses stratified random 80/20 because the original time-split minimum was not met.
- State that LightGBM and the existing XGBoost result both reach 91.7% accuracy, but the test set has only 24 rows.

## Add T+7 Experiment

- Use `reports/thesis_assets/table_t7_exright_model_results.csv`.
- Figures: `chart_t7_exright_accuracy.png` and `chart_t7_exright_roc_auc.png`.
- Use `reports/thesis_assets/t1_t7_experiment_summary_for_latex.md` for interpretation.
- Separate time-split all-event results from random-split subset results.
- Do not report the best 96.2% subset result without its subset name, coverage, 52-row test set, split type, and threshold-optimization caveat.