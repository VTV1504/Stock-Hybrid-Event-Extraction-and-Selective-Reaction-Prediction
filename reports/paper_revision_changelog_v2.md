# Paper Revision Changelog V2

This changelog records manuscript-only changes made against `revised_paper_draft.md`. No experiment was run, no controlling artifact was changed, and no final-test outcome was used to define a new model, subgroup, threshold, or horizon.

## Horizons Changed

The main confirmatory horizon policy now uses T+3, T+5, and T+10. T+1 remains an originally designed immediate-reaction horizon, but learned-model evaluation is explicitly protocol-blocked because the authorized calibration partitions contain one class. Its majority-class result is retained only as descriptive context.

## T+7 Handling

T+7 was removed from the Abstract, main partition table, main result table, selective-result table, calibration table, and principal conclusions. The manuscript retains only brief statements that the separately versioned T+7 run is supplementary post-hoc evidence and is not part of the confirmatory horizon set.

## T+5 Restored

T+5 was restored from the controlling experiment `revision-v1-clean-20260826-r2`. The manuscript now reports 1,868 binary observations, final partition sizes of 969 training, 79 calibration-fit, 38 calibration-policy, and 728 final-test observations, together with controlling majority, event-prior, Logistic Regression, Random Forest, and XGBoost metrics. T+5 selective-prediction and calibration values were also restored from the controlling artifacts.

## Abstract Shortened

The Abstract was reduced from approximately 350 to 246 words. It preserves the problem, method, chronological protocol, primary T+3 metrics, 100% T+3 selective coverage, temporal instability, and conservative conclusion. Detailed dataset counts, source-row counts, and T+7 results were removed.

## Related Work Changes

The Transformer citation is now used only to support the architectural foundation of modern language models. Direct discussion of structured extraction is supported by verified ACL references on schema-conditioned and schema-driven information extraction. Verified references on BloombergGPT and temporal distribution shift in financial NLP were added to improve coverage of recent literature.

## Reference Gaps/TODOs

The references for Gemma, CafeF, and vnstock were retained. Internal HTML TODO comments identify two remaining source gaps: official provider documentation for raw-versus-adjusted OHLCV conventions and an official Vietnamese trading-session calendar source. A separate TODO notes that an official benchmark methodology should be added if a verified index replaces the equal-weighted proxy. No unsupported source metadata was invented.

## Duplicate-Event Clarification

The duplicate-event paragraph now distinguishes broad semantic grouping from literal row duplication. It explains that ticker/ex-right-date/event-type groups may contain multiple articles, repeated announcements, multiple event components, or economically distinct records. It also states that exact duplicate event identifiers and duplicate price ticker-date rows are absent, and that future semantic adjudication must be preregistered.

## Timestamp Wording

The unsupported hard-coded `15:00 Asia/Ho_Chi_Minh` timestamp was replaced with `after completion of the adjusted event-day trading session`. The manuscript continues to state that `close_a` and `volume_a` are available, no `a+1` information is used, and no intraday or pre-close deployment claim is made.

## Feature-Drift Wording

Section 5.6 now includes a compact table of verified standardized mean differences from the temporal-distribution-shift artifact. It reports the largest calibration-period and final-test shifts, explains the sign and magnitude of SMD, and states that no formal cutoff was preregistered. The full feature-level table remains supplementary.

## Calibration Wording

The calibration discussion now distinguishes leakage control from calibration effectiveness. It states that final-test outcomes were not used to repair calibration while acknowledging that fitted calibrators often failed to transfer out of time. T+5 calibration values replace the former T+7 rows.

## Reproducibility Trimming

The Reproducibility Statement was reduced to two paragraphs. It retains the controlling experiment ID, dataset versioning, feature policy, seed, split dates, purge, embargo, calibration and policy selection, and clustered bootstrap. Full hashes, internal paths, and the detailed test inventory are delegated to supplementary repository artifacts.

## AI Declaration Cleanup

The author-facing sentence about adapting the declaration to a venue policy was removed. The declaration remains submission-ready and states the limited roles of ChatGPT and local Gemma, excludes AI generation of predictions and outcomes, and assigns scientific responsibility to the authors.

## Consistency Checks Performed

The manuscript was searched for T+3, T+5, T+7, T+10, legacy high-accuracy values, subgroup names, old coverage values, and old experiment-count language. Abstract, Methodology, Experimental Design, Results, Discussion, Conclusion, and Reproducibility were checked for horizon consistency. T+5 sample counts, split sizes, model metrics, selective metrics, calibration metrics, and clustered intervals were checked against controlling artifacts. Figure placeholders were retained; the obsolete T+7 discrimination image reference was converted to a T+3/T+5/T+10 placeholder because the existing image represented the wrong horizon set. Author-only LaTeX notes were enclosed in an HTML comment.

| Item | Status |
|---|---|
| T+3/T+5/T+10 main horizons | PASS |
| T+1 blocked handling | PASS |
| T+7 post-hoc minimized | PASS |
| Abstract concise | PASS |
| Selective prediction wording | PASS |
| Risk-coverage placeholder preserved | PASS |
| No legacy high-accuracy claim | PASS |
| Duplicate-event wording clarified | PASS |
| Market proxy wording correct | PASS |
| Prediction timestamp defensible | PASS |
| Calibration wording corrected | PASS |
| AI Declaration submission-ready | PASS |
| Figures placeholders preserved | PASS |
| Main text free of author-only notes | PASS |
| References verified/no fabrication | PASS |
