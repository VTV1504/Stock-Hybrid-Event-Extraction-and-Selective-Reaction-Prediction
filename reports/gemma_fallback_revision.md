# Gemma Fallback Revision Audit

## Invocation Policy

The architecture is rule-first. Gemma is invoked only by LLM/fallback policy when rule extraction is missing important fields or fails validation; cached responses can be reused. The revision evaluation does not rerun Gemma.

## Input and Schema

The prompt uses title plus event-related snippets, truncates long input, requests JSON only, and supports multiple events. Expected fields include ticker, event type, corporate-action dates, dividend/rights terms, and confidence.

## Acceptance Chain

`LLM response -> JSON recovery/parser -> schema normalization -> event/date/economic validation -> valid/warning/invalid`. Raw model text is never treated as ground truth. Provider, model, policy context, and prompt content contribute to the cache key.

## Failure Handling

Connection, timeout, HTTP, malformed JSON, and missing-response errors raise explicit provider exceptions. The extractor logs a warning and falls back to the rule parser, so LLM availability does not control evaluation reproducibility.

## Remaining Validation Gap

There is no human gold set separating rule-only and Gemma-assisted extraction quality. No provider-specific precision/recall/F1 is reported.