# Final Paper Revision File Manifest

The authoritative paper-editing package is:

`reports/paper_revision_final/`

It contains only the revised paper-facing horizons T+1, T+3, T+7, and T+10.
T+5 experiment artifacts remain unchanged under the original experiment
directory for reproducibility, but no T+5 result table or figure is included
in the final package.

## Start Here

1. `reports/paper_revision_final/paper_results.md`
   - Complete English interpretation and reporting recommendations.
2. `reports/paper_revision_final/paper_table_compact.csv`
   - Compact table for direct LaTeX conversion.
3. `reports/paper_revision_final/model_metrics.csv`
   - Full metrics for majority class, event prior, Logistic Regression, Random
     Forest, and XGBoost.
4. `reports/paper_revision_final/confidence_intervals.csv`
   - Ticker-clustered 95% bootstrap confidence intervals.
5. `reports/paper_revision_final/selective_metrics.csv`
   - Coverage, abstention, selective risk, selective accuracy, and AURC.

## Method and Audit Files

1. `reports/paper_revision_final/evaluation_protocol.md`
2. `reports/paper_revision_final/technical_completion_report.md`
3. `reports/paper_revision_final/leakage_audit.md`
4. `reports/paper_revision_final/prediction_timestamp_audit.md`
5. `reports/paper_revision_final/purged_embargo_split_report.md`
6. `reports/paper_revision_final/calibration_report.md`
7. `reports/paper_revision_final/selective_prediction_report.md`
8. `reports/paper_revision_final/dataset_accounting.md`

## Supporting Tables

1. `reports/paper_revision_final/risk_coverage.csv`
2. `reports/paper_revision_final/split_accounting.csv`
3. `reports/paper_revision_final/horizon_confidence_intervals.csv`
4. `reports/paper_revision_final/horizon_selective_results.csv`
5. `reports/paper_revision_final/neutral_zone_sensitivity.csv`
6. `reports/paper_revision_final/rolling_origin_tplus3.csv`
7. `reports/paper_revision_final/temporal_distribution_shift.csv`
8. `reports/paper_revision_final/robustness_index.csv`
9. `reports/paper_revision_final/paper_experiment_manifest.json`
10. `reports/paper_revision_final/checksums.csv`

## Figures

1. `reports/paper_revision_final/figures/revised_horizon_discrimination.png`
2. `reports/paper_revision_final/figures/rolling_origin_tplus3.png`
3. `reports/paper_revision_final/figures/risk_coverage/`
4. `reports/paper_revision_final/figures/calibration/`

## Evidence Status Required in the Paper

- T+3 and T+10 are confirmatory revision-v1 results.
- T+1 learned models are protocol-blocked because the authorized 2024
  calibration partitions are single-class.
- T+7 is a supplementary post-hoc horizon amendment. It follows the same
  leakage-controlled methodology but was specified after the original
  revision-v1 final-test access.
- LightGBM is not part of the revised baseline family.

Do not use legacy random-split metrics, test-selected subgroups, original T+5
tables, or earlier 75%-97% claims as revised paper evidence.
