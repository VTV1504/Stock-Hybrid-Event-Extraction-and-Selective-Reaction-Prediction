# Hybrid Financial Event Extraction and Out-of-Time Prediction of Corporate-Action Price Reactions in Vietnam

Research summary of `paper_ieee/event_stock_reaction_ieee.pdf`, prepared on 14 December 2026. The summary follows the current six-page IEEE manuscript and its frozen controlling experiment, `revision-v1-clean-20260826-r2`. Numerical results below are those reported in the paper; historical random-split experiments are not substituted for its out-of-time evidence.

## Basic Summary

The study develops an auditable framework for extracting Vietnamese corporate-action events from financial news and evaluating whether those events help predict subsequent market-adjusted stock-price reactions. It combines deterministic extraction, optional local large-language-model assistance, financial validation, ticker-specific trading-session windows, tabular classifiers and selective prediction.

The LLM converts unstructured text into structured event records. Return prediction is performed by conventional machine-learning models, including Logistic Regression, Random Forest and XGBoost. The evaluated dataset has rule-based extraction provenance throughout, so the prediction results do not establish an incremental benefit from the LLM component.

The strongest confirmatory evidence occurs at T+3, meaning three ticker-specific trading sessions after the ex-right event anchor. On 676 final-test observations, XGBoost achieves ROC-AUC 0.6437 and PR-AUC 0.5024, while Random Forest achieves balanced accuracy 0.6067 and F1 0.6253. These results indicate modest short-horizon discrimination. Longer-horizon performance is weak, and the frozen T+3 confidence policies retain every observation, providing no abstention benefit at their selected operating points.

## Background

Corporate actions affect shareholder entitlements and issuer capital structures. Cash dividends distribute money, stock dividends increase shares outstanding, and rights issues permit existing shareholders to subscribe to additional shares. Their price reactions can depend on action terms, liquidity, volatility, pre-event price trends and wider market conditions.

Vietnamese financial news frequently presents corporate-action information in semi-structured lists containing multiple companies, dates and entitlements. A ticker can appear in one paragraph while the relevant ex-right or payment date appears in another part of the same block. Misidentified issuers or dates can therefore contaminate subsequent price alignment and labels.

A separate challenge is temporal evaluation. A model that separates randomly mixed historical observations may not generalize to later market periods. Moreover, probability confidence is useful for selective prediction only if it reliably identifies cases that will be easier to classify in the future. These considerations motivate chronological evaluation, calibration diagnostics and explicit coverage reporting.

## Research Objectives

The primary objective is to determine whether structured Vietnamese corporate-action information supports prediction of market-adjusted price reactions on a later, fixed evaluation period. A second objective is to assess whether confidence-based abstention offers a useful coverage-versus-error trade-off under temporal distribution shift.

The engineering objective is to preserve traceability from news articles through structured records, trading-session windows and model outputs. The scientific objective is to report discrimination, threshold-dependent performance, calibration and uncertainty together, while exposing extraction, benchmark and information-availability limitations. The framework is an empirical integration of established methods rather than a new learning algorithm.

## Core Ideas

1. **Rule-first structured extraction.** Ticker-local rules process common article formats before optional local Gemma fallback handles incomplete records. Both paths share a deterministic validator and retain source provenance.
2. **Session-based event alignment.** Outcomes are indexed within each ticker's sorted trading history, avoiding calendar-day and cross-ticker indexing errors.
3. **Market-adjusted targets with a neutral zone.** Stock returns are compared with an explicit equal-weighted price-universe proxy. Small abnormal reactions remain in analysis data but are excluded from binary fitting.
4. **Chronological separation of decisions.** Model fitting, calibration, policy selection and final evaluation use distinct periods. Purging and embargo control overlapping outcome windows at outer boundaries.
5. **Selective evaluation without assuming a benefit.** Models may abstain according to frozen confidence policies, but the value of abstention must be demonstrated through coverage, selective risk and risk-coverage curves.

## Methodology

### Data and event extraction

The news collection period is **1 January 2020 to 20 May 2026**. CafeF listing titles are filtered for dividends, ex-right schedules, rights subscriptions, record dates and additional issuance. Removing duplicate URLs yields 1,596 cached articles.

The block-based parser recognizes ticker-leading patterns, Vietnamese action-date phrases, day-first dates, percentages and monetary expressions. It propagates ticker context within a local block and checks ticker candidates against the available price universe. Explicit ex-right dates take priority; conservative recovery from a record date uses the previous ticker-specific trading session and records an inference flag.

When rules produce no event or miss critical information, relevant snippets can be sent to local Gemma. The prompt requests a fixed JSON schema and prohibits price forecasting. Responses are cached, normalized and validated for event type, required terms, date formats and date ordering. Validation status measures consistency with rules, not human-verified extraction accuracy.

The final export contains 7,035 events: 2,453 valid, 4,560 warning and 22 invalid. Across all statuses, 3,154 have parseable ex-right dates; 3,132 of those belong to usable-status events. The modeling export contains 2,470 price-window rows. All exported events and modeling rows carry rule-based provenance.

### Prices, event windows and features

Real daily OHLCV data come from vnstock with a CafeF historical-price fallback. The frozen price file contains 237,683 observations for 219 tickers; synthetic rows are excluded from this research cohort.

The anchor `a` is the ex-right trading session. If the stated date is not observed, alignment uses the next ticker-specific trading session, or the previous one when no later session is available, with the adjustment direction retained. Windows span `a-10` to `a+10`; an outcome at horizon `h` requires the anchor close and the close `h` trading sessions later.

The frozen policy uses 63 variables describing event type and terms, dividend measures, pre-event returns, volatility, volume anomalies, seasonal context, pretrends and extraction/date metadata. Ticker identity and future prices, returns and labels are excluded from predictors. Imputation and categorical encoding are fitted on training data only.

The nominal prediction time is after the anchor session closes because anchor-session close and volume are inputs. Source dates were extracted from page text rather than verified first-publication metadata. Consequently, this convention does not by itself demonstrate that every article was available at the nominal prediction time.

### Labels and market proxy

For each horizon:

```text
stock_return_h = close[a+h] / close[a] - 1
abnormal_return_h = stock_return_h - market_proxy_return_h
```

The proxy averages available close-to-previous-observed-close ticker returns on each date and compounds these daily averages. It is used as a market proxy; it is neither the official VN-Index nor a verified total-return series. Its contributors vary with price coverage, and absent ticker dates are not filled onto a common calendar.

The controlling neutral threshold is 1%. A positive abnormal return above 1% receives label 1, a return below -1% receives label 0, and returns in the inclusive interval [-1%, 1%] are neutral. Neutral cases are retained for analysis and excluded from binary fitting. Confirmatory horizons are T+1, T+3, T+5 and T+10. The separate T+7 amendment is supplementary post-hoc evidence.

### Training and evaluation

Models fit on 2020-2023 events. January-June 2024 fits sigmoid probability calibration; July-December 2024 selects classification and abstention thresholds. The final period is 1 January 2025 to 20 May 2026. Bounded hyperparameter selection uses expanding-window validation within training. Outer-partition controls use a maximum T+10 outcome endpoint and a two-session embargo.

| Horizon | Training | Calibration fit | Policy selection | Final test |
| --- | ---: | ---: | ---: | ---: |
| T+1 | 601 | 22 | 22 | 384 |
| T+3 | 853 | 57 | 28 | 676 |
| T+5 | 969 | 79 | 38 | 728 |
| T+10 | 1,044 | 73 | 49 | 917 |

Comparators include a training-majority rule, a smoothed event-type prior, L2 Logistic Regression, Random Forest and XGBoost. The selected forests use 300 trees and maximum depth 6. T+3 XGBoost uses 300 trees, depth 3, learning rate 0.05, row/column subsampling 0.8, minimum child weight 3 and regularization; T+10 selects 180 trees and depth 2. The random seed is 42.

Evaluation combines accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, expected calibration error, coverage, selective risk and area under the risk-coverage curve. Reported uncertainty uses 500 ticker-clustered bootstrap replicates.

## Spotlights & Key Results

### T+3 provides the clearest confirmatory discrimination

| Model | Final N | Accuracy | Balanced accuracy | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training majority | 676 | 0.5828 | 0.5000 | 0.0000 | 0.5000 | 0.4172 |
| Event-type prior | 676 | 0.4645 | 0.5245 | 0.5800 | 0.5382 | 0.4385 |
| Logistic Regression | 676 | 0.3328 | 0.3178 | 0.2211 | 0.3007 | 0.3963 |
| Random Forest | 676 | 0.5621 | 0.6067 | 0.6253 | 0.6277 | 0.4685 |
| XGBoost | 676 | 0.5459 | 0.5928 | 0.6167 | 0.6437 | 0.5024 |

Random Forest leads the learned models on balanced accuracy and F1; XGBoost leads on ranking metrics. Neither exceeds the negative-majority rule in ordinary accuracy. This illustrates why accuracy alone is insufficient under imbalance. The clustered 95% interval is [0.5065, 0.6958] for Random Forest balanced accuracy and [0.3227, 0.6842] for XGBoost PR-AUC, indicating substantial uncertainty.

### Longer horizons and selective policies remain weak

At T+5, Random Forest and XGBoost ROC-AUC values are 0.5397 and 0.5212. At T+10 they fall to 0.3949 and 0.4287. These findings do not support stable medium-horizon discrimination.

Both T+3 frozen confidence policies retain all 676 test observations. Their operating points therefore provide no abstention benefit. T+5 XGBoost retains 76.37% of cases but achieves only 43.88% selected accuracy; T+10 retains more than 92% for both nonlinear models. Retrospective curves describe confidence ranking, without authorizing new final-test threshold selection.

### T+1 is blocked by the calibration protocol

The T+1 calibration-fit partition contains 22 negative examples and no positives, preventing the required sigmoid calibration fit. The policy partition has 19 negatives and three positives. Learned-model T+1 scores are therefore not reported under this protocol. Its training-majority baseline attains accuracy 0.5651 on 384 final cases.

### Temporal shift is a central finding

Rolling-origin T+3 XGBoost evaluation shows positive prevalence increasing from 8.0% in 2024 to 16.6% in 2025 and 55.1% in 2026. ROC-AUC changes from 0.7079 to 0.5050 and 0.4875, while calibrated expected calibration error changes from approximately 0.227 to 0.075 and 0.390. Ranking, threshold performance and calibration do not move together; the increased 2026 PR-AUC must be read against its higher prevalence baseline.

### Publication-time sensitivity qualifies interpretation

Seventy of 2,470 modeling rows have recorded article dates after their anchor, including 11 T+3 final-test cases. Excluding those 11 and 12 same-day cases leaves 653 T+3 observations. Rescoring the unchanged predictions gives Random Forest balanced accuracy 0.5970 and XGBoost ROC-AUC 0.6305; prevalence rises from 0.4172 to 0.4319. This is retrospective test-only sensitivity. It neither verifies first publication nor removes potentially ineligible rows from model fitting.

## Limits & Future Work

Extraction precision and recall remain unknown because there is no adjudicated human gold standard. Rule-based provenance throughout the modeling cohort prevents a claim of LLM uplift. Future work needs a complete matched rule-only/LLM-only/hybrid experiment and independent annotation of missed events and populated fields.

The retrospective equal-weighted universe can introduce composition bias, and stored metadata do not establish a verified raw-versus-adjusted price convention or total-return interpretation. An official-index benchmark sensitivity requires independently documented, compatible data. Repeated coverage also limits independence: 1,961 modeling rows belong to 517 repeated ticker-adjusted-date-type groups. Such groups can contain repeated reports or distinct components; semantic identity requires adjudication rather than automatic removal by ticker and date.

Source publication timing must be verified before fitting future models. Small, shifting calibration samples constrain the present protocol, and a new locked period is needed for further generalization claims. Economic evaluation additionally requires prespecified execution rules, fees, taxes, slippage and liquidity constraints. The current classification metrics do not demonstrate investment profitability or causal event effects.

## Contributions

The study contributes a traceable Vietnamese corporate-action research framework linking news records, validation, real-price windows, leakage-aware feature restrictions and chronological model evaluation. Its methodological value lies in making these stages auditable and in evaluating discrimination, calibration, uncertainty and selective risk together.

Its empirical contribution is evidence of modest T+3 structure alongside weak longer horizons, protocol-blocked T+1 calibration and substantial temporal shift. The failure of the frozen confidence policies to deliver a T+3 abstention benefit is also informative. These findings motivate more rigorous extraction assessment, verified information availability and benchmark provenance before stronger deployment or economic claims are made.

### Source guide

- Current manuscript and bibliography: `paper_ieee/event_stock_reaction_ieee.pdf`, `.tex`, and `references.bib`.
- Frozen experiment: `reports/experiments/revision-v1-clean-20260826-r2/`.
- Corrected majority baseline: `reports/results/baseline/revision-v1-clean-20260826-r2_majority_correction.csv`.
- Publication sensitivity and current reviewer-status evidence: `camera_ready/publication_time_audit.md`, `camera_ready/reviewer_response_matrix.md`, and `camera_ready/v2/`.
- Post-hoc T+7 details: `paper_ieee/supplementary_material.pdf`.
- Layout-only repair and local PDF checks: `paper_ieee/layout_audit/gutter_fix_report.txt`.
