# Event Extraction Validation Revision

## Rule Parser

The parser splits CafeF list/table text into blocks, detects a validated three-character Vietnamese ticker, propagates the current ticker only within the article/block sequence, rejects unknown event types, and extracts labeled ex-right, record, and payment dates. Ticker candidates are checked against the available price universe when supplied. Missing ticker inference is limited to local evidence, a unique title ticker, or a unique article ticker.

Ex-right dates prioritize explicit GDKHQ labels. When absent, the recovery pipeline can use a ticker-local record date and records the inference source/confidence; low-confidence dates are not silently promoted.

## Validation Rules

Validation checks ticker presence, event-type vocabulary, ISO dates, ex-right <= record date, dividend-rate/value consistency, and event-specific required fields. Events are retained with valid/warning/invalid audit status rather than silently discarded.

- Validated rows: 7035
- Validation statuses: `{'warning': 4560, 'valid': 2453, 'invalid': 22}`
- Extraction methods: `{'rule_based': 7035}`
- Recovered rows: 7035
- Ex-right date source distribution (top values): `{'not_recovered': 3881, 'inferred_from_record_date': 1925, 'explicit': 594, 'ticker_block': 299, 'explicit_gdkhq_in_block': 178, 'previous_trading_day_from_record_date': 144, 'unique_ticker_article': 14}`

## Gold-Set Status

No manually annotated gold set was found in the repository. Therefore ticker/event/date extraction precision, recall, and F1 are NOT AVAILABLE and must not be claimed. Existing validation-status counts measure rule consistency, not extraction accuracy against human ground truth.