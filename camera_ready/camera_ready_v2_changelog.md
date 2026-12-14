# Camera-ready round-2 changelog

Date: 12 November 2026. Controlling experiment: `revision-v1-clean-20260826-r2`.

## Preservation and scope

The accepted manuscript remains in `accepted_snapshot/`. A distinct pre-edit round-1 checkpoint, including canonical LaTeX, is in `round1_checkpoint/` with a SHA-256 manifest. No accepted dataset, predictor, original cache, threshold, split or confirmatory result is changed. The original artifact inventory is rechecked after publication. No news or prices are crawled, no gold labels are fabricated, and no economic backtest or new predictor fitting is performed.

Final changes are published to `../paper_ieee/event_stock_reaction_ieee.tex` and `.pdf`, not left only in audit drafts. `paper_camera_ready_v2.pdf` is an identical copy. Supplementary material remains separate from the six-page main paper.

## Manuscript changes

1. III-B distinguishes the nominal after-close feature timestamp from verified availability. The text now states that page-text date extraction does not establish first publication, and captured clocks do not certify intraday timing.
2. VI includes an explicitly retrospective T+3 date-proxy restriction: N=653 after removing 11 recorded late and 12 same-day observations, RF BAcc 0.5970, XGBoost ROC-AUC 0.6305, prevalence 0.4319 versus 0.4172. No refit or removal from the accepted cohort occurs. Training contamination and timestamp semantics remain unresolved.
3. Figure 1 now calls the feature step "At-anchor features" instead of an unconditional "Leakage-safe" label.
4. The envelope after Dung T. Cao is enlarged using a vector TikZ symbol, not an emoji/font glyph. Names, order, affiliation and the existing corresponding-author note are unchanged. No email is invented.
5. Supplementary IV documents the incomplete 20-article extraction attempt and the 55-article blank annotation packet. Supplementary V adds the zero-removal exact-record check. Supplementary VI/Table IV adds six T+3 date-mask rows and their limitations.
6. Main Tables I-IV, all confirmatory numbers, clustered CIs, Figures 2-4 and the post-hoc-only status of T+7 are preserved. There is still only one T+7 sentence in the main text. No new citation or unsupported scientific claim is introduced.

## New audit evidence

- `publication_time_audit.md`: every row and all horizons/partitions, 70 late records from 28 URLs, 61 same-day records, 14 late rows with unverified earlier-source candidates; none rescued.
- `ablation_report_v2.md`: fixed 20-article pilot; four real local requests, one response, three 90-second timeouts, then 16 unattempted. Rule-only 52 events/24 windows. Complete LLM comparison BLOCKED, not reported as accuracy or uplift.
- `gold_standard_status.md`: 55 seed-42 sampled full articles and blank human annotation template. Genuine independent annotation/adjudication remains BLOCKED.
- `benchmark_sensitivity_v2.md`: previous-observed-close implementation, collector adjustment-metadata loss and primary-source documentation. No verified alternative index/adjustment pair; no invented sensitivity metrics.
- `deduplication_sensitivity.md`: outcome-independent exact within-source policy removes zero of 2,470 rows; semantic review remains necessary for 1,961 members in 517 groups.
- `reviewer_response_matrix.md`: all eight weak aspects with work, evidence, location, residual limitation and honest status: two RESOLVED, four PARTIAL, one BLOCKED, one FUTURE WORK.

## Reproduction

From the repository root, `python -B camera_ready/scripts/audit_sensitivities_v2.py` reconstructs publication/deduplication saved-prediction checks. `prepare_round2.py` retains an existing plan rather than resampling. `run_extraction_ablation_v2.py` is the bounded pilot source; preserve its existing ledger before conducting any new inference attempt. Never treat a rerun with changed resource settings as the same run.

`build_camera_ready.py` performs a fresh isolated TeX/BibTeX build and local PDF checks; `sync_paper_ieee.py` publishes verified sources to the canonical directory while checking accepted snapshots. `audit_camera_ready.py` checks frozen inputs/predictions and target arithmetic; `verify_printed_results.py` checks 280 printed cells/CI endpoints. `finalize_round2.py` verifies round-2 artifacts and creates final aliases/source ZIP and the hash manifest. These scripts use the existing repository environment and dependencies; no training command is required.

## Qualification

The new mask metrics and zero-removal identity sensitivity are retrospective, not independent out-of-time confirmation. The extraction pilot's failure rate is an operational result under its resource budget, not a general model-quality estimate. First-publication proof, gold labels, semantic adjudication, verified index conventions, economic evaluation, EDAS author reconciliation and IEEE PDF eXpress certification remain researcher actions.
