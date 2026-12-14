# Paper Revision Changelog V3

This changelog records editorial and documentation changes made from `revised_paper_draft_v2.md` to `revised_paper_draft_v3.md`. No experiment was run, and the controlling experiment, dataset, feature policy, splits, thresholds, model selection, and numerical results were not changed.

## T+7 Supplementary Handling

T+7 is confined to one dedicated supplementary post-hoc subsection after the confirmatory horizon comparison. The subsection explains that the amendment was run to preserve continuity with the earlier manuscript's seven-session horizon and to provide an intermediate comparison between T+5 and T+10. It reports pooled and selective Random Forest and XGBoost metrics directly from `revision-v1-1-posthoc-t7-20260827`, while emphasizing that the horizon was specified after original final-test access. T+7 remains absent from the Abstract, confirmatory tables, calibration table, Discussion, and Conclusion and does not support the main claims.

## Reference TODO Handling

Repository notes and references were inspected for official documentation covering raw-versus-adjusted OHLCV conventions, Vietnamese trading-session calendars, and benchmark-index methodology. No sufficiently complete verified metadata was available locally. The three reference TODO comments were therefore removed rather than converted into unsupported citations. The surrounding prose remains conservative: it does not claim raw-versus-adjusted robustness, does not assign an unsupported clock time to session completion, and does not identify the equal-weighted proxy as VNINDEX.

## Financial Event Extraction References

The repository was first searched for directly verifiable financial-event-extraction references. A subsequent search of the official ACL Anthology verified two suitable publications: Jacobs and Hoste (2020) on fine-grained economic-event extraction from business news, and Huang et al. (2024) on Chinese financial text-to-event extraction from raw text and the FINEED dataset. Both were added with direct ACL Anthology links. Related Work distinguishes their languages, event taxonomies, and evaluation settings from the present Vietnamese corporate-action task.

## Table 6 Artifact Verification

Every Random Forest and XGBoost row in Table 6 was compared directly with `reports/experiments/revision-v1-clean-20260826-r2/revision_model_metrics.csv`. No table value required correction. In particular, the controlling Random Forest T+10 row is: selection threshold 0.692563, coverage 0.9291167, selected N 852, selective risk 0.4624413, selective accuracy 0.5375587, selective F1 0.2566038, selective ROC-AUC 0.4314540, and AURC 0.4056312. The manuscript's four-decimal values are correct rounded representations.

## Neutral-Zone 0.5% Interpretation

The paragraph following Table 8 now explains the apparently conflicting 0.5% metrics. The sensitivity artifact records a calibration-policy classification threshold of 0.10, which classifies every final-test observation as positive. Consequently, accuracy equals positive prevalence (0.4419), recall is 1.0, balanced accuracy is 0.5, and F1 is 0.6129. ROC-AUC of 0.6403 remains a ranking metric and does not establish useful two-class separation at the selected operating threshold.

## Table 9 Interpretation

A concise paragraph now distinguishes the yearly changes in prevalence, discrimination, and calibration. It cautions that the 2024 ROC-AUC is based on only eight positive cases, identifies 2025 as near-chance ranking with the lowest ECE, and explains that the higher 2026 PR-AUC approximately matches the sharply increased positive prevalence rather than indicating stronger discrimination.

## SMD Table Corrected

Table 10 was retitled from “Largest verified absolute standardized mean differences” to “Largest standardized mean differences by magnitude relative to training.” Signed SMD values were preserved. The explanation that sign indicates direction, magnitude indicates shift size, and no formal cutoff was preregistered remains unchanged.

## Purge/Embargo Wording Verified

The implementation in `src/evaluation/splitting.py`, the controlling manifest, protocol tests, and `purged_embargo_split_report.md` were inspected. They confirm that outcome overlap is purged using the maximum T+10 horizon and that a two-trading-session embargo is configured at relevant chronological partition boundaries. Wording in the Abstract, Experimental Design, and Reproducibility Statement now uses “purging based on the maximum T+10 outcome horizon” instead of the potentially ambiguous “ten-session purge.”

## Target-Count Terminology Normalized

All horizon-specific count rows in Table 1 now use “non-neutral binary rows.” The T+10 interpretation separately retains the fact that 72 additional rows lack a T+10 outcome.

## T+5 Wording Corrected

The unsupported description “threshold-sensitive” was replaced by “weak discrimination and unstable thresholded performance.” No T+5 metric or interpretation was otherwise changed.

## Prediction Timestamp Limitation Clarified

Section 3.7 now distinguishes event-session feature availability from article observability. It states that the framework does not claim that the corresponding article was observable before the event-session close and that operational timing is defined only at daily resolution because reliable intraday publication timestamps are unavailable.

## Feature Section Tightened

Section 3.8 was shortened while preserving the 63-feature count, six feature groups, ticker exclusion, future-derived-variable exclusion, legacy global-score exclusion, and train-fitted preprocessing. The historical comparison logic was verified in `src/labels/advanced_labeling.py`: rows are ordered by ticker and event date, and current intensity is compared with a `shift(1)` prior event and a shifted expanding mean. The manuscript now describes this logic directly without introducing a new formula.

## Abstract Tightened

The Abstract was reduced from 246 to 217 words, approximately 12%. It retains the chronological protocol, maximum-horizon purge wording, T+3 balanced accuracy and ranking metrics, 100% T+3 selective coverage, temporal instability, and the rejection of universal high-accuracy claims.

## Main-Result Caution Strengthened

Section 6.1 now places the caution that ticker-clustered uncertainty remains substantial in the same sentence group as the favorable T+3 ROC-AUC and PR-AUC comparison. The subsequent limitations concerning wide intervals and majority-baseline accuracy remain intact.

## Related-Work Scope Corrected

Vaswani et al. remains cited only for the Transformer foundation. IEPile is described as schema-conditioned information extraction, and the second structured-extraction reference is described specifically as extraction from heterogeneous tables. The manuscript explicitly states that these general studies do not directly establish financial-news extraction performance.

## Final Consistency Audit

The manuscript was searched for all requested horizons, `threshold-sensitive`, SMD terminology, target-count terminology, TODO markers, unsupported clock time, VNINDEX wording, raw/adjusted-price claims, post-hoc language, and legacy high-accuracy subgroup terms. T+7 is restricted to one clearly labelled supplementary subsection and the hidden editorial reminder; it does not enter any confirmatory table or principal conclusion. No TODO marker, legacy subgroup claim, or unsupported intraday deployment claim remains. All four figure locations remain present, and the ten Markdown tables retain consistent column structure.

| Item | Status |
|---|---|
| T+7 confined to labelled supplementary post-hoc analysis | PASS |
| T+3/T+5/T+10 remain confirmatory horizons | PASS |
| No reference TODO in main text | PASS |
| No fabricated references | PASS |
| Direct financial-event extraction refs checked | PASS |
| SMD title/sign consistent | PASS |
| Purge wording matches implementation | PASS |
| Target-row terminology consistent | PASS |
| “threshold-sensitive” removed or justified | PASS |
| Prediction timestamp limitation clear | PASS |
| Feature section concise and reproducible | PASS |
| Abstract concise | PASS |
| No legacy high-accuracy claim | PASS |
| No intraday deployment claim | PASS |
| Reproducibility statement consistent | PASS |
| Main manuscript free of TODO markers | PASS |
