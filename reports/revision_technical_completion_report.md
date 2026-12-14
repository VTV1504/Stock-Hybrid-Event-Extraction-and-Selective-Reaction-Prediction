# Revision Technical Completion Report

## Executive conclusion

A new, versioned evaluation path was added without overwriting legacy datasets or results. It removes confirmed test-driven thresholding and whole-dataset preprocessing from the controlling path, uses chronological train/calibration/final-test partitions with trading-session purge/embargo, and reports weak or negative findings without selecting a favorable final-test subgroup. The controlling final-test access was experiment `revision-v1-clean-20260826-r2`; the paper-facing horizons are T+1, T+3, T+7, and T+10.

The original learned models were not changed after this final-test access. A subsequent majority-baseline correction replaced only an invalid semantic implementation (the original constant baseline had incorrectly passed through calibration/threshold logic); it did not use final outcomes to tune a learned decision. T+7 was then added as a versioned supplementary post-hoc horizon amendment because the paper uses T+7. Original T+5 artifacts remain preserved for audit but are excluded from every final paper-facing table.

## 1. Files changed

- `requirements.txt`

## 2. Files added

- `configs/revision_evaluation.json`
- `configs/revision_evaluation_t7_posthoc.json`
- `src/evaluation/config.py`
- `src/evaluation/features.py`
- `src/evaluation/splitting.py`
- `src/evaluation/prediction.py`
- `src/evaluation/metrics.py`
- `src/evaluation/models.py`
- `src/evaluation/uncertainty.py`
- `src/evaluation/timestamp.py`
- `scripts/revision_audit.py`
- `scripts/run_revision_experiments.py`
- `scripts/run_neutral_zone_sensitivity.py`
- `scripts/run_revision_temporal_analyses.py`
- `scripts/write_revision_component_audits.py`
- `scripts/correct_revision_majority_baseline.py`
- `scripts/build_revision_completion_report.py`
- `scripts/build_revision_horizon_paper_results.py`
- `tests/test_revision_protocol.py`

## 3. Experiments run

- Controlling chronological experiment: `revision-v1-clean-20260826-r2` (paper uses its T+1 guard, T+3, and T+10 results).
- Supplementary T+7 amendment: `revision-v1-1-posthoc-t7-20260827` using the same leakage-controlled methodology.
- T+5 was evaluated in r2 but is excluded from the final paper-facing horizon set and retained only in the immutable audit trail.
- T+1 protocol check: skipped learned models because authorized calibration partitions lacked both classes.
- Fixed neutral-zone sensitivity: 0%, 0.5%, 1.0%, 1.5%, 2.0% at T+3.
- Rolling-origin T+3 tests for 2024, 2025, and 2026.
- Repository, dataset, leakage, extraction, Gemma, price-convention, and abnormal-return audits.
- One earlier run without `-r2` timed out and is explicitly non-controlling/incomplete.

## 4. Dataset

T+1/T+3/T+10 use `data/processed/ml_dataset_abnormal_full.csv` (SHA-256 `16e563782bd5352b8469ec8c7bd2667b1a64243a61cefe5bbd561f0ec0ccca86`), derived from 2,470 valid event windows. T+7 uses `data/processed/ml_dataset_T7_exright_full.csv` (SHA-256 `a43995fc14c9faa792fbdc54a426e10eee8b1575b3436b622eea2064921cd7ab`), containing 2,430 complete T+7 windows. Real prices are `data/raw/price_data_real.csv` (237,683 rows, 219 tickers, no mock flags; SHA-256 `6cfcbcdd2b8aca02e8ff87e2b864b1bd5d97a34287f00c903f274d6da88867b9`).

## 5. Split dates

Training uses 2020-01-01 to 2023-12-31; calibration uses 2024; final evaluation uses 2025-01-01 to 2026-05-20. Calibration is internally separated into fit and policy-selection halves.

## 6. Purge

All boundaries use a conservative T+10 trading-session outcome horizon. Removed counts and outcome maxima are reported for every horizon in `reports/purged_embargo_split_report.md`.

## 7. Embargo

A two-trading-session embargo is centralized in config. Observed removals are logged; the test suite verifies that an observation inside an embargo interval cannot survive.

## 8. Features

The frozen feature policy is `revision-safe-v1` with 63 columns. Future closes/returns/labels, ticker identity, and known globally-derived legacy scores are excluded. Imputation and encoding are fit inside each training pipeline.

## 9. Target

The target version is market-adjusted abnormal return with a fixed +/-1% neutral zone. Each horizon is filtered independently; neutral observations remain outside binary fitting/evaluation. The benchmark is an equal-weighted market proxy because verified VNINDEX data is absent.

## 10. Models

The common protocol evaluates training-majority, smoothed event prior, Logistic Regression, Random Forest, and XGBoost. Ticker is not provided to any model.

## 11. Hyperparameters

Candidate sets are bounded in `src/evaluation/models.py`; learned-model selection uses only expanding-window folds inside 2020-2023. Exact selected parameters are stored per model/horizon in the manifest and model metrics CSV.

## 12. Calibration

Sigmoid calibration is model-specific and fit only on early 2024. It often worsened Brier/ECE on 2025+, so calibration is documented as an unsuccessful correction under drift rather than presented as an improvement.

## 13. Selection rule

Selection uses `max(p, 1-p)` on calibrated probabilities. The cut-off is fixed on late 2024 with minimum coverage/sample constraints. The final test only receives the frozen function.

## 14. Thresholds

Class thresholds maximize balanced accuracy on late 2024 only. Selection thresholds are also chosen on late 2024. Majority classification is fixed to the training-majority class with no threshold search.

## 15-17. Coverage, selective risk, and AURC

| model | horizon | final_test_n | final_accuracy | final_balanced_accuracy | final_f1 | final_roc_auc | final_pr_auc | selective_coverage | selective_risk | aurc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost | 3.0000 | 676.0000 | 0.5459 | 0.5928 | 0.6167 | 0.6437 | 0.5024 | 1.0000 | 0.4541 | 0.3615 |
| xgboost | 7.0000 | 857.0000 | 0.4177 | 0.5473 | 0.5358 | 0.5400 | 0.3499 | 0.1797 | 0.3377 | 0.4523 |
| xgboost | 10.0000 | 917.0000 | 0.5376 | 0.4388 | 0.1055 | 0.4287 | 0.3101 | 0.9607 | 0.4438 | 0.3760 |

T+3 selected every final observation. At T+7, Random Forest and XGBoost reach selective accuracy of about 68.2% and 66.2%, but at only 15.1% and 18.0% coverage with wide clustered confidence intervals. T+10 abstention does not establish a stable predictive regime. Full curves are saved rather than cherry-picking one operating point.

## 18. Baseline metrics

| model | horizon | final_test_n | final_accuracy | final_balanced_accuracy | final_f1 | final_roc_auc | final_pr_auc | selective_coverage | selective_risk | aurc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority_class | 1.0000 | 384.0000 | 0.5651 | 0.5000 | 0.0000 | 0.5000 | 0.4349 | 1.0000 | 0.4349 | 0.3533 |
| event_prior | 3.0000 | 676.0000 | 0.4645 | 0.5245 | 0.5800 | 0.5382 | 0.4385 | 1.0000 | 0.5355 | 0.4667 |
| logistic_regression | 3.0000 | 676.0000 | 0.3328 | 0.3178 | 0.2211 | 0.3007 | 0.3963 | 1.0000 | 0.6672 | 0.5332 |
| majority_class | 3.0000 | 676.0000 | 0.5828 | 0.5000 | 0.0000 | 0.5000 | 0.4172 | 1.0000 | 0.4172 | 0.3060 |
| random_forest | 3.0000 | 676.0000 | 0.5621 | 0.6067 | 0.6253 | 0.6277 | 0.4685 | 1.0000 | 0.4379 | 0.3284 |
| xgboost | 3.0000 | 676.0000 | 0.5459 | 0.5928 | 0.6167 | 0.6437 | 0.5024 | 1.0000 | 0.4541 | 0.3615 |
| event_prior | 7.0000 | 857.0000 | 0.6313 | 0.5139 | 0.1980 | 0.5121 | 0.3544 | 1.0000 | 0.3687 | 0.2838 |
| logistic_regression | 7.0000 | 857.0000 | 0.3501 | 0.4932 | 0.5058 | 0.5490 | 0.3724 | 0.1645 | 0.7234 | 0.6280 |
| majority_class | 7.0000 | 857.0000 | 0.6534 | 0.5000 | 0.0000 | 0.5000 | 0.3466 | 1.0000 | 0.3466 | 0.2578 |
| random_forest | 7.0000 | 857.0000 | 0.4107 | 0.5388 | 0.5294 | 0.5434 | 0.3665 | 0.1505 | 0.3178 | 0.4689 |
| xgboost | 7.0000 | 857.0000 | 0.4177 | 0.5473 | 0.5358 | 0.5400 | 0.3499 | 0.1797 | 0.3377 | 0.4523 |
| event_prior | 10.0000 | 917.0000 | 0.5878 | 0.4808 | 0.1330 | 0.4691 | 0.3505 | 0.8888 | 0.3742 | 0.3158 |
| logistic_regression | 10.0000 | 917.0000 | 0.5289 | 0.4716 | 0.2871 | 0.4513 | 0.3426 | 0.9073 | 0.4495 | 0.3343 |
| majority_class | 10.0000 | 917.0000 | 0.6358 | 0.5000 | 0.0000 | 0.5000 | 0.3642 | 1.0000 | 0.3642 | 0.2552 |
| random_forest | 10.0000 | 917.0000 | 0.5049 | 0.4438 | 0.2433 | 0.3949 | 0.2971 | 0.9291 | 0.4624 | 0.4056 |
| xgboost | 10.0000 | 917.0000 | 0.5376 | 0.4388 | 0.1055 | 0.4287 | 0.3101 | 0.9607 | 0.4438 | 0.3760 |

The corrected majority rows supersede only the majority rows inside the original r2 metrics file. T+7 rows come from the versioned amendment. Apparently high majority accuracy at T+7/T+10 is class imbalance: majority balanced accuracy is 0.5 and positive-class F1 is zero.

## 19. Confidence intervals

`reports/results/baseline/revision_final_confidence_intervals.csv` contains 90 ticker-clustered percentile intervals from 500 fixed-seed bootstrap replicates. Learned-model rows cover accuracy, balanced accuracy, F1, PR-AUC, selective accuracy, and risk; the non-selective majority baseline reports the four applicable classification metrics. Wide intervals are retained rather than suppressed.

## 20. Neutral-zone sensitivity

| neutral_zone | total_binary_n | excluded_neutral_n | positive_prevalence | final_test_n | accuracy | balanced_accuracy | f1 | pr_auc | roc_auc | aurc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0000 | 2470.0000 | 0.0000 | 0.4745 | 1060.0000 | 0.4953 | 0.4743 | 0.1039 | 0.4422 | 0.4939 | 0.4128 |
| 0.0050 | 1968.0000 | 502.0000 | 0.4419 | 774.0000 | 0.4419 | 0.5000 | 0.6129 | 0.5089 | 0.6403 | 0.5973 |
| 0.0100 | 1682.0000 | 788.0000 | 0.4172 | 676.0000 | 0.5459 | 0.5928 | 0.6167 | 0.5024 | 0.6437 | 0.3615 |
| 0.0150 | 1454.0000 | 1016.0000 | 0.3875 | 578.0000 | 0.6125 | 0.5000 | 0.0000 | 0.3170 | 0.3903 | 0.3979 |
| 0.0200 | 1176.0000 | 1294.0000 | 0.3850 | 439.0000 | 0.6128 | 0.5037 | 0.0556 | 0.4811 | 0.6321 | 0.2651 |

The grid was predefined. Results are robustness descriptions and were not used to replace the controlling +/-1% target after observing final performance.

## 21. Robustness analyses completed

Price provenance and mock flags, target formula, fixed neutral-zone grid, chronological rolling-origin behavior, feature/label/event-composition drift, extraction/recovery rules, and Gemma acceptance logic were audited. Rolling-origin results are:

| test_year | train_n | test_n | test_positive_prevalence | accuracy | balanced_accuracy | f1 | roc_auc | pr_auc | calibrated_ece |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2024.0000 | 747.0000 | 100.0000 | 0.0800 | 0.7300 | 0.4538 | 0.0690 | 0.7079 | 0.1521 | 0.2267 |
| 2025.0000 | 853.0000 | 235.0000 | 0.1660 | 0.5362 | 0.5063 | 0.2483 | 0.5050 | 0.2090 | 0.0752 |
| 2026.0000 | 958.0000 | 434.0000 | 0.5507 | 0.4724 | 0.5124 | 0.1965 | 0.4875 | 0.5477 | 0.3896 |

## 22. Tests

Sixteen tests pass via `python -m unittest tests.test_revision_protocol -v`, covering all 14 mandatory invariants, majority-baseline training semantics, and exclusion of T+7 metadata/future fields.

## 23. Remaining issues

- Calibration partitions are small and nonstationary; sigmoid calibration frequently degrades final calibration.
- Duplicate semantic events are common even though event IDs are unique; deduplication policy needs a preregistered scientific decision before changing the dataset.
- The after-close prediction timestamp is necessary because close/volume at event day are features; publication time is not reliably available.
- The market proxy is not a verified VNINDEX total-return series.
- Results vary sharply over years, especially with the 2026 prevalence shift.
- Earlier legacy subgroup and random-split claims remain archival and must not be mixed with this protocol.

## 24. Experiments not safely completed

- Market-model abnormal returns were not estimated: no fixed pre-event estimation-window methodology and no verified index series are available.
- Raw-versus-adjusted return comparison was not run: the price files expose one OHLCV convention rather than independently verified raw and adjusted fields.
- Extraction precision/recall/F1 was not computed: no manually annotated gold set exists.
- T+1 learned-model final metrics were not produced: its authorized calibration partitions are single-class.
- Isotonic calibration was not used because the calibration partitions are too small for a defensible fit.

## 25. Decisions required from the researcher

- Decide whether to manually adjudicate semantic duplicate events before any new versioned experiment.
- Decide whether to acquire a verified VNINDEX/raw-adjusted price source and preregister a market-model estimation window.
- Decide whether to create a blinded extraction gold set for parser/LLM accuracy measurement.
- Decide whether the paper should retain T+1 as an explicitly blocked horizon or redesign calibration only in a future protocol.
- Treat r2 and the T+7 amendment as frozen; any new hypothesis should receive a new protocol version and later out-of-time data.

## Final-test handling disclosure

The r2 run was the first controlling access to 2025+ outcomes. Learned model, feature, neutral zone, probability calibrator, and thresholds were frozen before that access. T+7 was specified afterward because the paper requires that horizon and is explicitly labelled supplementary post-hoc. The post-run majority correction was a definition repair, not an accuracy-driven model change. No T+5 result is included in the final paper-facing files.

## Completion checklist

| Item | Status | Evidence |
| --- | --- | --- |
| Leakage audit | PASS | reports/leakage_audit_revision.md; confirmed legacy leakage isolated |
| Chronological split | PASS | both manifests and combined split accounting; 16 protocol tests |
| Purge | PASS | reports/purged_embargo_split_report.md |
| Embargo | PASS | configured T+2 and tested; removals logged per horizon |
| Calibration | PASS | fit only on calibration_fit; negative results retained |
| Selection rule | PASS | confidence threshold chosen only on calibration_policy |
| Coverage | PASS | full curves and frozen final coverage saved |
| Risk | PASS | selective risk and accuracy tested as complements |
| AURC | PASS | dense reproducible risk-coverage integration |
| Baselines | PASS | majority, event prior, LR, RF, XGBoost; T+1 guard noted |
| Statistical CI | PASS | ticker-clustered bootstrap, 500 replicates |
| Neutral sensitivity | PASS | fixed 0/0.5/1/1.5/2% grid; descriptive final results |
| Reproducibility | PASS | config, hashes, manifest, seed, tests, artifacts |