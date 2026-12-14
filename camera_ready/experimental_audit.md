# Camera-ready experimental audit

Audit initiated on 2026-11-12 before manuscript editing. Controlling experiment: `revision-v1-clean-20260826-r2`. This audit documents an already inspected test period; it does not constitute a new confirmatory experiment.

## Preservation and sources

The working branch is `rivf2026-camera-ready`, created from `d95987fa1669febd53734b8e162bae52ba2c0cc1`. The source manuscript was `paper_ieee/event_stock_reaction_ieee.tex`, with its PDF, bibliography, figures and supplementary material. The local source is treated as the accepted-version working source supplied by the author; its identity with the exact EDAS upload cannot be independently established without that upload. All 43 inventoried original IEEE files are preserved with their original hashes in `camera_ready/accepted_snapshot/`. Under the user's subsequent explicit instruction, final manuscript, bibliography, figures and supplementary files are synchronized back to `paper_ieee/`, including `event_stock_reaction_ieee.tex` and `.pdf`. The synchronization ledger is `audit/paper_ieee_sync_manifest.json`. No original dataset, experiment, model or research report is overwritten.

The controlling manifest verifies the current dataset SHA-256 `16e563782bd5352b8469ec8c7bd2667b1a64243a61cefe5bbd561f0ec0ccca86`, real-price SHA-256 `6cfcbcdd2b8aca02e8ff87e2b864b1bd5d97a34287f00c903f274d6da88867b9`, and configuration SHA-256. Sources are `data/processed/ml_dataset_abnormal_full.csv`, `data/raw/price_data_real.csv`, and `configs/revision_evaluation.json`.

## Initial evidence map

| Paper component | Controlling source | Required verification |
| --- | --- | --- |
| Main model table and abstract | `reports/experiments/revision-v1-clean-20260826-r2/revision_model_metrics.csv` and saved final predictions | Recompute metrics from frozen predictions; do not refit |
| Training-majority rows | `reports/results/baseline/revision-v1-clean-20260826-r2_majority_correction.csv` | Use the explicit correction, not the original calibrated majority rows |
| Selective table and curves | Experiment-local risk-coverage CSVs and metrics | Verify frozen policy coverage, risk, selected counts and AURC |
| Clustered uncertainty | Experiment-local `confidence_intervals_all.csv` | Verify RF T+3 BAcc and XGB T+3 PR-AUC intervals |
| Rolling-origin table/figure | `reports/results/temporal/rolling_origin_tplus3.csv` | Verify 2024/2026 prevalence and calibration; retrospective evidence |
| Neutral-zone table | `reports/results/sensitivity/neutral_zone_sensitivity.csv` | Verify all printed cells; sensitivity is not new confirmation |
| Split mechanics | Config, experiment manifest, `src/evaluation/splitting.py` | Reproduce partition/class accounting; document session-union purge |
| Extraction provenance | Validated/recovered events and full modeling dataset | Existing modeling rows all carry `rule_based`; do not claim measured LLM uplift |
| Market target | `src/labels/advanced_labeling.py` and stored OHLCV | Verify equal-weight daily proxy; no verified official index/adjustment pair found |
| T+7 supplement | `revision-v1-1-posthoc-t7-20260827` | Keep explicitly post-hoc |

## Completed verification

`scripts/audit_camera_ready.py` verifies the input hashes, reconstructs the frozen splits, checks target arithmetic and recomputes 330 stored metric values from the original final predictions. All 330 pass. These computations evaluate saved outputs; they do not fit or retune a model. The original artifact inventory is stored in `audit/original_artifact_inventory.csv`; rerunning the audit refuses a changed original hash.

`scripts/verify_printed_results.py` checks 250 printed numeric cells/CI endpoints: 105 main Table I, 30 selective operating-point cells, 30 neutral-zone cells, 21 rolling-origin cells, 48 T+7 supplementary cells, 12 T+1 class-count cells, and four CI endpoints. All pass at the printed rounding precision. See `audit/all_printed_numeric_checks.csv`. Figure generation reads the same frozen metrics, risk-coverage CSVs and rolling-origin CSV directly; no fitted curves or new test-selected thresholds are substituted.

The controlling configuration SHA-256 is `04a04c25a6783ceaa29e814ffa934c32cd4ba2dedf493d4a9341ba8b775c4240`. The existing majority correction is essential: the original experiment CSV contains a calibrated-majority implementation, whereas the paper reports the separately corrected training-majority rule. The accepted table already used that correction and it remains in force. No new correction was selected from final-test performance.

## Findings that affect scientific interpretation

1. **Extraction provenance:** all 7,035 event exports and 2,470 modeling rows are tagged `rule_based`. The architecture supports LLM fallback, but the controlling evidence does not demonstrate incremental LLM benefit. The paper now states that distinction in the abstract, methods, limitations and conclusion.
2. **Status/date accounting:** 2,453 valid, 4,560 warning and 22 invalid events sum to 7,035. There are 3,154 parseable ex-right dates across all statuses, but only 3,132 among the 7,013 usable-status rows. The original wording incorrectly attached 3,154 to the usable subset; corrected without changing any row.
3. **T+1:** train negative/positive counts are 338/263; calibration-fit 22/0; policy 19/3; final 217/167. Only calibration-fit is single-class. The required sigmoid fit is blocked; the later policy set cannot remedy it. The original broad claim about both 2024 partitions is corrected. No learned T+1 model was fitted.
4. **Frozen temporal controls:** train ends 2023-12-31; calibration-fit covers early 2024; policy covers late 2024; final ends 2026-05-20. The implementation uses the observed-session union for the outer T+10 endpoint guard and two-session embargo. An additional ticker-specific endpoint audit found no retained outer-boundary crossings. Inner candidate search uses expanding training folds; the manuscript no longer implies that outer purging is implemented identically inside every inner fold.
5. **Information availability:** 70/2,470 rows have an article publication date after their anchor; 61 are same-day with no reliable intraday time. The T+3 final partition contains 11 late-publication rows out of 676. This is an unresolved point-in-time eligibility limitation, not a clean prospective trading simulation. It is now explicit in the main paper and supplement. No rows were removed after looking at results, and no new confirmatory claim is made.
6. **Benchmark:** 237,683 real-price rows cover 219 tickers (236,543 vnstock; 1,140 CafeF), with no explicit mock rows, duplicate ticker/date pairs or missing closes. The implemented benchmark compounds cross-sectional daily means of available close-to-previous-observed-close returns. Contributions vary (median 149, maximum 205); an initial no-return date is initialized to zero. Twelve stock/proxy/abnormal-return checks across four horizons match the stored targets for all 2,470 rows within 1e-10. This is arithmetic verification, not proof of unbiased composition or adjusted/total-return correctness. No verified official index or adjusted/raw pair is available.
7. **Identity:** 1,961 modeling rows belong to 517 repeated ticker/date/type groups, of which 171 span multiple URLs. Exact parser deduplication operates within an article using terms and description; global semantic identity is not resolved. No group was mechanically dropped. The effective independent event count may be lower than the row count; ticker clustering does not remove all date-level dependence.
8. **T+7:** the supplementary 1,960 count is the sum of retained partitions (989/71/43/857), not the entire pre-guard binary cohort. Its description is corrected. Metrics remain those of `revision-v1-1-posthoc-t7-20260827`, explicitly post-hoc.

## Verified outcome anchors

- T+3 XGBoost ROC-AUC 0.6436755, PR-AUC 0.5024245; RF BAcc 0.6067250 and F1 0.6253165. RF BAcc clustered 95% CI [0.5065462, 0.6958083]; XGB PR-AUC CI [0.3226731, 0.6841976], 500 ticker-clustered replicates.
- T+5 RF/XGB ROC-AUC 0.5397/0.5212; T+10 RF/XGB 0.3949/0.4287. These weak outcomes are preserved, not replaced with T+7.
- T+3 RF/XGB frozen selective coverage is 1.0. Risk-coverage traces are retrospective diagnostics, not final-test threshold selection.
- Rolling-origin positive prevalence is 0.0800/0.1660/0.5507 in 2024/2025/2026. Calibrated ECE is 0.2267/0.0752/0.3896. The 2026 PR-AUC rise does not establish improved ROC ranking.
- At neutral threshold 0.5%, final N=774 and the selected class threshold is 0.10; all final cases are predicted positive. Precision and accuracy equal prevalence, 0.4419, despite ROC-AUC 0.6403. This is a sensitivity result, not a new target choice.

## Analyses actually executed

An isolated current-code rule-only replay used all 1,596 cached articles and the 219-ticker price universe. It returned 6,548 events, 2,648 parseable dates and 2,543 diagnostic windows; extraction/validation took 10.79 s and window checks 1.63 s locally. No news or price data were crawled, no LLM was called, and no downstream model was retrained. Different historical recovery/universe choices prevent interpreting its yield difference as a matched extraction ablation. Details and runtime logs: `ablation_report.md`, `audit/rule_only_replay/`.

A 44-article blinded pilot packet and empty annotation template were prepared. No annotator labels or extraction precision/recall/F1 were manufactured. Missing gold labels, matched three-arm extraction evidence, an official benchmark series, verified adjustment conventions and adjudicated event identity remain explicitly blocked or partial. A read-only Ollama model-list request succeeded and verified a currently installed model digest, but did not perform inference or identify the historical cache checkpoint. Thus the full ablation is outstanding, not claimed impossible because of server unavailability. The corresponding detailed reports and response matrix state those boundaries.

## Submission boundary

Local author order is preserved and only Dung T. Cao is marked corresponding author. Public accepted-list spelling/order differs and requires author/EDAS reconciliation. Public RIVF/IEEE rules, bibliography checks and clean-build QA are recorded separately. Local PDF checks are not PDF eXpress certification, nor an upload, copyright transfer or acceptance of the scientific caveats by the organizers.
