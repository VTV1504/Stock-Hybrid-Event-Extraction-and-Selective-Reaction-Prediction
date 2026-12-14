# Publication-time audit and retrospective sensitivity

Status: PARTIAL. Frozen confirmatory results are unchanged. No classifier, calibrator or threshold was refitted. The masks were recorded in `v2/analysis_plan.json` before these sensitivity metrics were computed. This is not a new prospective validation and cannot remove training/calibration contamination.

## Timestamp provenance

`CafeFArticleCrawler._extract_published_at` takes the first matching date/time string from whole-page text. `run_pipeline.add_article_raw_text` normalizes this into `published_date`; events inherit it as `source_published_date`. `crawled_at` is separately generated in UTC. The archive does not preserve schema.org `datePublished`/`dateModified`, the selected DOM element, or versioned HTML. Consequently, the stored time cannot establish first publication versus update, and the captured clock cannot be treated as verified publication-time availability. This is not simply an assumption that the crawl date is the publication date. We do not re-fetch current pages as proof of historical availability.

`publication_all_rows.csv` traces every row; `publication_late_rows.csv` and `late_row_feature_records.csv` contain the late cases, source URLs, raw timestamp strings, descriptions and the 63-column feature-record hashes. Missing, inconsistent or nonparseable timestamps are classified separately from before/same-day/after-anchor comparisons. Same-day clocks are deliberately untrusted.

## Counts

```json
{
  "rows": 2470,
  "publication_counts": {
    "before_anchor": 2339,
    "after_anchor": 70,
    "on_anchor_clock_unverified": 61
  },
  "late_distinct_urls": 28,
  "earlier_source_candidate_pairs": 44,
  "late_rows_with_candidate": 14,
  "rescued_rows": 0,
  "strict_duplicate_members": 0,
  "exact_duplicates_removed": 0,
  "rows_after_exact_dedup": 2470,
  "manual_review_rows": 1961
}
```

| horizon | partition | after_anchor | before_anchor | missing_or_inconsistent | on_anchor_clock_unverified |
| --- | --- | --- | --- | --- | --- |
| 1 | calibration_fit | 0 | 18 | 0 | 4 |
| 1 | calibration_policy | 3 | 12 | 0 | 7 |
| 1 | final_test | 12 | 358 | 0 | 14 |
| 1 | train | 29 | 560 | 0 | 12 |
| 3 | calibration_fit | 7 | 46 | 0 | 4 |
| 3 | calibration_policy | 5 | 16 | 0 | 7 |
| 3 | final_test | 11 | 653 | 0 | 12 |
| 3 | train | 33 | 813 | 0 | 7 |
| 5 | calibration_fit | 7 | 67 | 0 | 5 |
| 5 | calibration_policy | 7 | 23 | 0 | 8 |
| 5 | final_test | 11 | 705 | 0 | 12 |
| 5 | train | 31 | 926 | 0 | 12 |
| 10 | calibration_fit | 7 | 61 | 0 | 5 |
| 10 | calibration_policy | 7 | 34 | 0 | 8 |
| 10 | final_test | 16 | 887 | 0 | 14 |
| 10 | train | 34 | 992 | 0 | 18 |

See `v2/publication_partition_counts.csv` for machine-readable counts.

## Rescoring frozen predictions

| model | mask | n | positive_prevalence | balanced_accuracy | roc_auc | pr_auc |
| --- | --- | --- | --- | --- | --- | --- |
| random_forest | frozen_all | 676 | 0.4172 | 0.6067 | 0.6277 | 0.4685 |
| random_forest | on_or_before_date_proxy | 665 | 0.4241 | 0.6050 | 0.6242 | 0.4735 |
| random_forest | strict_before_date_proxy | 653 | 0.4319 | 0.5970 | 0.6174 | 0.4777 |
| xgboost | frozen_all | 676 | 0.4172 | 0.5928 | 0.6437 | 0.5024 |
| xgboost | on_or_before_date_proxy | 665 | 0.4241 | 0.5907 | 0.6397 | 0.5063 |
| xgboost | strict_before_date_proxy | 653 | 0.4319 | 0.5821 | 0.6305 | 0.5071 |

`on_or_before_date_proxy` excludes recorded post-anchor and inconsistent/missing dates; `strict_before_date_proxy` additionally excludes all same-day cases. Both are date-proxy restrictions, NOT verified first-publication eligibility. All available models at T+3/T+5/T+10 and the corrected T+1 training-majority rule are in `v2/publication_time_sensitivity.csv`. T+1 learned models remain protocol-blocked.

Models and thresholds remain those fitted/calibrated on the original partitions, including their potentially ineligible rows. Thus a small metric change after test-only filtering does not prove leakage is harmless or produce a deployable model. A proper future refit must lock eligibility before fitting/calibration and evaluate a new period. The old final test cannot choose between the two masks.

The strict T+3 restriction removes 11 late and 12 same-day cases, all negative. The 282 positives remain, raising prevalence from 0.4172 to 0.4319. In particular, the higher restricted PR-AUC is not evidence of a better method: its prevalence baseline and evaluated cohort have changed.

## Earlier-source evidence

`v2/earlier_source_candidates.csv` lists cross-URL candidates within the controlling modeling rows with the same ticker/anchor/type and an earlier recorded date. This is not an exhaustive entity search of all cached text or external sources. These are retrieval leads only: coarse event identity and recorded publication dates do not verify identical terms or first-publication time. No row is rescued, re-timestamped or silently reassigned to another source. Human source/identity adjudication with time-stamped archival evidence remains required.
