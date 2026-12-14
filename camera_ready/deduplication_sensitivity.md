# Event identity and deduplication sensitivity

Status: **PARTIAL**. A narrow exact-record diagnostic is complete; semantic identity adjudication and its downstream impact remain blocked by missing human decisions. The controlling 2,470-row cohort is unchanged.

## Different meanings of duplicate

The cached corpus has no identical source URLs or identical article texts. The parser removes within-article duplicates using ticker, event type, ex-right/record/payment dates and description. These protections do not establish cross-article economic identity. Multiple reports of one entitlement may be semantic duplicates; separate tranches, action components or entitlement periods may legitimately share ticker, date and broad type.

The controlling dataset contains 1,961 rows in 517 repeated ticker--adjusted-date--type groups, of which 171 span source URLs. These are review candidates, not 1,961 proven duplicates. Removing all but one per coarse group would change the estimand without adequate evidence.

## Predefined narrow sensitivity

Before recomputing metrics, `v2/analysis_plan.json` fixes exact matching within a source URL on ticker, adjusted event date, event type, ex-right/record/payment dates, cash dividend rate/amount, stock dividend rate, rights ratio, issue price and event description. Only Unicode NFKC, case and whitespace normalization are applied. Descriptions must be nonempty. Price outcomes, predictions, target labels and test performance are excluded from identity keys. An exact repeat would retain the first row in existing input order, not the most favorable outcome.

There are **zero exact-record duplicate members and zero removed rows** under this policy: 2,470 before and 2,470 after. Saved-prediction sample sizes, prevalence, BAcc, ROC-AUC and PR-AUC are identical before/after for all available frozen horizons/models. `v2/deduplication_sensitivity.csv` contains both versions; `v2/exact_record_duplicate_members.csv` is a header-only audit output, not a failed computation. This negative finding does not prove that semantic duplicates are absent.

For example, T+3 remains 676 final-test observations at prevalence 0.4172; RF BAcc/ROC/PR are 0.6067/0.6277/0.4685 and XGBoost values are 0.5928/0.6437/0.5024. No model, calibrator or threshold was refitted. The exercise is retrospective saved-prediction rescoring and is not independent confirmation.

## Manual identity review

`v2/semantic_identity_review_template.csv` contains all 1,961 candidate members with event IDs, source URLs, ticker, dates, type, descriptions and financial terms. Reviewer, canonical identity, supporting source evidence and adjudication fields are blank; model outcomes are withheld. Two independent reviewers should classify each candidate relation as same economic action, distinct component, or uncertain, documenting issuer, entitlement period, tranche and terms. An adjudicator reconciles disagreements and preserves both original decisions.

Uncertain groups remain unmerged. Same ticker/date alone is insufficient. Before outcome evaluation, freeze a policy for resolved identical actions (including canonical-source selection based on evidence/availability, not performance) and retain distinct components. Report row counts, class prevalence and chronological evaluation before/after on common definitions. Any evaluation on the already accessed final period is exploratory; it cannot choose the deduplication policy or replace the accepted results.
