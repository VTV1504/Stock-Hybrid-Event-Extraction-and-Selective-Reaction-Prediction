# Gold-standard status, round 2

Status: **BLOCKED: independent human annotation and adjudication have not been supplied.** Repository annotation artifacts are blank protocols/templates, not human labels. No extraction precision, recall, F1 or agreement statistic is calculated.

## Frozen sample and provenance

`scripts/prepare_round2.py` samples cached source articles with seed 42 and records article hashes. The version-2 packet contains 55 unique articles: 12 multi-event, 12 single-warning, 12 no-extracted-event, all 11 invalid-containing and all eight single-valid articles. Strata are mutually exclusive using the documented priority invalid, no-event, multi-event, single-warning, single-valid. The corresponding full-cohort stratum counts are 11, 356, 1,165, 56 and eight (1,596 total). Status is solely a curator sampling variable, never a reference label.

Files: `v2/gold_sampling_manifest.csv` is curator-only; `v2/gold_articles.jsonl` contains full article text; `v2/annotation_template.csv` contains article identifiers and blank human fields. The 44-article round-1 packet is retained for provenance but is superseded for this annotation exercise; do not combine the packets as independent samples.

## Independent annotation instructions

Use the field definitions, one-to-one matching, strict/partial scoring and adjudication rules in `annotation_protocol.md`, with this 55-article packet replacing its older sample description. Provide separate copies of the blank template and complete article texts to two Vietnamese-finance-literate annotators. Withhold machine events, validity strata, pilot outputs, stock returns and model predictions. Do not tune the parser on this held-out packet before evaluation.

Annotate every supported action, including omissions and multiple actions in one article. Each event requires an article-local ID, issuer/ticker, action type and identity, ex-right/record/payment dates, cash rate and amount, stock-dividend rate, rights ratio and issue price where supported. Preserve tranche/entitlement-period distinctions. Add supporting text quotations, uncertainty notes, annotator ID and completion date. A blank field is not a negative label; an article is no-event only after human review. Dates are ISO; percentages are fractions; money is VND per share with a documented unit. Do not invent missing dates or years. Explicit dates and dates derived from record dates must be distinguished.

Lock the two independent versions before reconciliation. An adjudicator must record each disagreement, final decision and evidence while preserving the originals. Fix event matching and numeric tolerances before comparing machine outputs. A predicted duplicate can match a gold event only once; unmatched gold events count as misses. Report per-field support and precision/recall/F1, strict event exact match and partial identity matching separately. Article-level clustering and stratification must be acknowledged; a small oversampled pilot is not an unbiased population-accuracy estimate.

## Required researcher action

Assign two independent annotators and an adjudicator, collect genuine completed labels and release a versioned adjudicated file with provenance. Only then run extraction-quality scoring. No agent-generated annotation is substituted for this work. The main paper continues to state that structural validation is not extraction accuracy.
