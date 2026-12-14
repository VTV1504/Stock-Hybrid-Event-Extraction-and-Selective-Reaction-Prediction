# Benchmark construction and sensitivity audit

Status: PARTIAL for benchmark explanation and arithmetic verification; BLOCKED for verified official-index or raw-versus-adjusted sensitivity. No alternative target/model result was fabricated or selected using the final test.

## Actual implementation

`src/labels/advanced_labeling.py:build_market_benchmark` sorts observed rows within each ticker and computes `close / previous_observed_close - 1`. On each date it takes the unweighted mean over nonmissing ticker returns. It then compounds those cross-sectional daily means into a proxy level. The horizon market return is the ratio of that level at market-calendar position a+h to its level at a, minus one. It is not the arithmetic mean of independently computed ticker h-session returns.

The benchmark is an equal-weighted available-price-universe proxy used as a market proxy. It is neither the official VN-Index nor a verified total-return index, and it is not an estimated alpha/beta market-model residual. It was feasible because it could be reconstructed from the same stored real OHLCV file. This operational availability does not establish representativeness of the Vietnamese market.

## Observed data conventions

The frozen file has 237,683 rows for 219 tickers from 2020-01-02 through 2026-05-20: 236,543 vnstock rows and 1,140 CafeF rows. There are zero explicit mock rows, duplicate ticker/date rows or missing close values. There are zero verified VNINDEX/VN-INDEX rows and no raw/adjusted-close pair or corporate-action factor field.

The contributor count varies by date: median 149, maximum 205, minimum zero. The one zero-contributor date receives zero proxy return in the implementation, setting the starting level. A ticker's first observation contributes no return. Missing ticker dates are not filled to a market-wide calendar; its next return spans the gap between its own observed closes. There are 1,174 observed gaps longer than seven calendar days, a diagnostic that includes holidays and sparse coverage and is not by itself proof of missing exchange sessions. Full per-date contributor counts are in `audit/benchmark_daily_coverage.csv`.

The priced universe was assembled retrospectively, without a point-in-time constituent or delisting history. Equal weighting changes the economic benchmark relative to capitalization weighting, the event stock can contribute to its own proxy, and uneven coverage can change composition. Provider metadata does not verify corporate-action adjustment conventions. Stored close returns cannot be called total shareholder returns: cash entitlement, reinvestment and adjustment factors are not independently identified.

## Verification and information timing

`audit/benchmark_target_verification.csv` checks all 2,470 rows at each of the four horizons. Recomputed proxy returns, stock-close ratios and stock-minus-proxy abnormal returns match stored quantities within 1e-10, including missingness. No original label was changed. Forward returns remain targets only. The 63-column frozen feature list excludes ticker identity and forward-price/return/label columns.

Historical market features still inherit retrospective universe selection and unknown provider adjustment conventions. Also, 70 modeling rows have source publication dates after the event anchor; after-close feature definitions alone do not solve this article-availability problem. The main paper discloses the limitation, and `audit/availability_and_session_audit.csv` provides partition counts. The cohort is not filtered after inspecting its outcomes.

## Sensitivity boundary

A credible alternative needs an independently verified benchmark with its return/adjustment convention, coverage, retrieval provenance and predeclared alignment. It would then report label flips, prevalence, BAcc, ROC-AUC and PR-AUC on explicitly common rows, with unchanged chronological model/policy selection. Such a comparison on the existing final period would be retrospective. No verified alternative series or predeclared market-model estimation window is available here; these metric cells are unavailable, not zero. The existing neutral-zone sensitivity is retained but does not replace benchmark sensitivity.
