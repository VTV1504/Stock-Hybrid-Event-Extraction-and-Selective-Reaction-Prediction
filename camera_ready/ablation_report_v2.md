# Extraction ablation, round 2

Status: **BLOCKED for a completed three-arm comparison; PARTIAL for implementation and operational evidence.** This report does not claim extraction accuracy, LLM uplift, or downstream improvement.

## Frozen design and implementation

`v2/analysis_plan.json` and the article manifests were saved before inference. Seed 42 selects four articles from each of five mutually exclusive strata: single-valid, single-warning, invalid-containing, multi-event and no-extracted-event. The 20-article sample is deliberately stratified, not representative of the article population. No article was chosen using downstream prediction errors.

`scripts/run_extraction_ablation_v2.py` calls the existing block parser, prompt builder, JSON normalizer and deterministic validator. All arms receive the same title, publication-date context, ticker universe and up-to-2,800-character excerpt policy. The rule parser may use its built-in date inference; the separate historical conservative-recovery stage is not run. No news/price crawler or predictive-model trainer is invoked. The outputs are confined to `camera_ready/v2/ablation/`.

Rule-only never calls the model. LLM-only parses the model's JSON and validates it; failures are recorded, not replaced with rule results or counted as genuine no-event answers. Hybrid uses the existing missing-field/invalid-event gate and retains rules on inference failure. It consumes the same paired LLM response rather than making a second physical call. This pairing controls response variation but does not measure a separate cold-cache hybrid runtime. Seventeen of 20 articles meet the hybrid gate.

The local Ollama-compatible endpoint used `gemma4:e2b`, temperature 0, top-p 0.2, seed 42, an output budget of 1,536 tokens and a 90-second request timeout. The resource rule stops further inference after three consecutive failures. The exact installed model metadata/digest is in `v2/ablation/runtime_metadata.json`; prompt hashes, raw completed responses and individual timing/error records are retained. These bounded pilot settings are not a claim that all Gemma configurations fail.

## Execution and limitations

Four actual inference requests were sent, with zero pre-existing pilot cache hits. One completed in 76.06 seconds; the next three raised read timeouts at approximately 90 seconds each. The resource guard then left 16 articles unattempted. Requests totaled approximately 346.10 seconds of client-side waiting. A client timeout does not prove the local server stopped computing; server-side execution/queue state was not measured. No inference was retried or completion imputed.

Rule-only processed all 20 excerpts in approximately 0.130 seconds of measured extraction/validation time: 52 events, 18 valid, 28 warning, six invalid; 33/52 (63.46%) had parseable ex-right dates, and 24 diagnostic windows were usable. This excludes model-loading and dataset-I/O time. The one completed LLM response yielded one warning event without a parseable ex-right date and no window. The other 19 articles are **missing LLM evaluations**, consisting of three timeouts and 16 unattempted calls, not 19 valid zero-event answers. Consequently, a pooled LLM yield or date-rate comparison against 20 completed rule evaluations would be invalid.

Hybrid's operational output remains 52 events and 24 windows because failed/unattempted gated calls retain rule results, and the one successful response replaces one rule event with one warning event. Equal aggregate counts do not establish equal event content or extraction quality. The full three-arm experiment is incomplete; no comparative table is added to the main paper. The supplementary material reports only this resource-limited attempt and its boundaries.

## Reproduction artifacts

- `v2/ablation_sampling_manifest.csv`, `v2/ablation_articles.jsonl`: frozen sources and hashes.
- `v2/ablation/article_ledger.csv`: each article, gate, actual calls, cache usage, timing, success and error.
- `v2/ablation/arm_summary.csv`: operational totals, **not comparable accuracy estimates**. `route_equivalent_llm_requests` is the planned route count (20 or 17), not physical completed calls; `llm_failures_in_route` includes unattempted evaluations.
- `v2/ablation/*_events.csv`, `*_windows.csv`: isolated structural outputs.
- `v2/ablation/*.prompt.txt`, `*.response.json`: prompts and the one completed raw response.
- `scripts/run_extraction_ablation_v2.py`: source. Preserve this run before conducting another attempt with a separately locked configuration/output directory.

The supplied source supports independent arms, but a larger runtime allocation or different hardware needs a new operational protocol, not an outcome-selected rerun. Complete every arm on the same frozen articles before comparing structural yield. Human adjudicated labels are additionally necessary for precision/recall/F1. A downstream comparison would need controlled event identity/cohort composition and a new locked evaluation period; the already inspected final test cannot select an extraction configuration. The original 7,035 events, 2,470 modeling rows and all frozen model artifacts remain unchanged.
