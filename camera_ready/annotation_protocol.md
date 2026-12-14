# Human extraction annotation protocol

Status: BLOCKED for extraction accuracy until independent human annotation and adjudication are completed. No human ground truth or extraction precision/recall/F1 was created by the camera-ready audit.

## Sampling and blinding

The cached cohort contains 1,596 articles. A reproducible pilot sample of 44 distinct articles is stored in `annotation_articles.csv`, selected with seed 42. Curator-only strata are 12 articles with no extracted event, 12 single-warning articles, 12 multi-event articles, and all eight remaining single-event articles. Fourteen selected articles contain at least one machine-valid row and 21 contain at least one machine-warning row; these categories can overlap. Neither machine status proves correctness. A no-extracted-event article is a candidate for missed-event assessment, not an assumed negative article.

Give two Vietnamese-finance-literate annotators separate copies of `annotation_template.csv` and the corresponding `annotation_articles.csv`. Withhold `audit/annotation_sampling_manifest_curator_only.csv`, machine event outputs, model predictions and returns. Annotators work independently before reconciliation. The frozen sample must not be used to tune extraction rules before its evaluation. Because this is a small, deliberately stratified pilot, report per-stratum metrics and sample denominators; do not present unweighted pooled performance as a population estimate. A larger random article sample is needed for population-level claims.

## Annotation unit and fields

Read the complete article, including title, dates, paragraphs and table/list content. Record every supported corporate action, including events missed by the extractor. Copy a template row for each additional event and assign an article-local `gold_event_local_id`. Explicitly set `article_has_event=false` only after a human determines that the article contains no relevant event. An untouched blank row means unannotated, not negative.

Record ticker, event type, ex-right date, record date, payment date, cash dividend rate, cash dividend per share, stock dividend rate, rights ratio and issue price. Use the taxonomy cash_dividend, stock_dividend, mixed_dividend, rights_issue, public_offering, and unknown. Preserve mixed cash/stock components and distinguish separate issues or tranches. Record `event_identity` from issuer, action/entitlement period or tranche, action terms and relevant dates; do not equate every ticker/date pair with a single event. Quote the local supporting text in `evidence_quote`.

Use ISO dates and decimal rates (25% becomes 0.25). Monetary amounts are VND per share and are normalized without guessing an omitted currency/unit. Unknown fields stay blank with an explanation in `field_ambiguity`; use an explicit `not_applicable` annotation where the schema field does not apply. A missing year may be resolved only from unambiguous article context and must be documented. Gold ex-right dates are explicit textual facts. A record-date-based inferred ex-right date is a separate derivation, not silently treated as an explicitly mentioned gold date. Inference evaluation requires a separate annotation field or evaluation track.

## Event matching and scoring

Freeze matching rules before opening machine outputs. Match predictions to human events within each article using a one-to-one assignment. Exact identity requires the same ticker, compatible event type and action identity; dated events must agree on explicit ex-right or record date when supplied by gold. Unresolved many-to-one matches require adjudication rather than crediting all rows. Duplicate predicted events can match only once; unmatched predictions are false positives and unmatched gold events are false negatives.

Report strict event exact match separately from partial event identity match. Strict exact match requires agreement on all gold-applicable fields; an unsupported extra populated field is an error. Partial identity match measures correct event identification and is followed by field-level scoring, not counted as a fully correct event. Rates/amounts use fixed tolerances for rounding only (1e-6 for rates, VND 1 for amounts), exact normalized tickers and dates, and mathematically equivalent normalized rights ratios. Do not decide tolerances from model performance.

For each field, a correctly populated value is a true positive, an unsupported or incorrect value is a false positive, and an omitted or incorrect gold value is a false negative. Fields absent from both sides are not true positives. Record support, predicted-populated count, gold-populated count, precision, recall and F1; provide micro totals and per-field results. End-to-end recall includes unmatched gold events from no-extracted-event and multi-event articles. Separate entity/value accuracy conditional on a matched event from overall extraction recall. Stratification and article clustering must be reflected in uncertainty estimates once labels exist.

## Disagreements and release

Retain both original annotations, annotator IDs and completion dates. Resolve disagreements through a third adjudicator or documented consensus after both independent versions are locked. Keep disagreement categories, decisions and supporting evidence. Release adjudicated labels with a version/hash and matching specification. Until then, all extraction-quality metric cells remain unavailable; valid/warning/invalid frequencies are structural diagnostics only.
