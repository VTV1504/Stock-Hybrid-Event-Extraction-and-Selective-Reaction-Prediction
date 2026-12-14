# Hybrid Financial Event Extraction and Out-of-Time Prediction of Stock Price Reactions to Corporate Actions: Evidence from the Vietnamese Stock Market

**Author(s):** [Insert author names]  
**Affiliation(s):** [Insert affiliations]  
**Corresponding author:** [Insert corresponding author and email]

## Abstract

Corporate actions affect shareholder cash flows and financing expectations, yet their price effects are difficult to model from semi-structured financial news under changing market relationships. This paper presents an auditable Vietnamese-market framework combining rule-first extraction, local large-language-model assistance, deterministic validation, trading-session event windows, tabular machine learning, and selective classification. The language model only maps difficult text to a fixed event schema; it does not predict prices.

The evaluation limits temporal leakage and post-selection bias. Models are fitted on 2020-2023 events, sigmoid calibration and policy selection use separate halves of 2024, and the frozen final test covers 1 January 2025 to 20 May 2026. Purging is based on the maximum T+10 outcome horizon, with a two-session embargo at relevant partition boundaries. The target is a market-adjusted abnormal return with a predefined +/-1% neutral zone.

At the primary T+3 horizon, XGBoost obtains 59.28% balanced accuracy, ROC-AUC of 0.6437, and PR-AUC of 0.5024 on 676 final-test observations. Random Forest is stronger on thresholded metrics, whereas XGBoost provides stronger ranking metrics. The T+3 selective policy retains 100% coverage and therefore provides no abstention benefit. T+5 and T+10 are weaker or unstable, while rolling-origin results show substantial changes in prevalence, discrimination, and calibration. The evidence supports modest short-horizon structure, not universal high-accuracy forecasting or a consistently reliable out-of-time benefit from confidence-based abstention.

**Keywords:** corporate actions; financial event extraction; large language models; event study; selective classification; abnormal return; temporal distribution shift; XGBoost; Vietnamese stock market

## 1. Introduction

Corporate actions are discrete firm-level events that change the economic position of shareholders or the capital structure of an issuer. Cash dividends transfer value to shareholders, stock dividends increase the number of shares outstanding, and rights issues provide existing shareholders with an opportunity to purchase additional shares, often at a stated subscription price. These mechanisms differ economically and need not produce the same market response. Their realized price effects may also depend on liquidity, pre-event momentum, volatility, market conditions, and the speed with which information is incorporated into prices.

The Vietnamese stock market provides a relevant setting for event-based analysis. Corporate-action schedules are frequently reported in Vietnamese financial news, including list-like articles that mention several firms, several dates, and multiple event components. Such articles are useful to investors but are not directly suitable for statistical modeling. Tickers, event types, ex-right dates, record dates, payment dates, dividend rates, rights ratios, and issue prices must first be transformed into consistent structured records. Errors at this stage propagate into event-price matching, return calculation, labeling, and model evaluation.

A second difficulty is temporal reliability. Financial prediction datasets are non-stationary: class prevalence, feature distributions, and event-return relationships can vary across years. A random train-test split mixes market periods and can overstate practical generalization. Likewise, choosing subgroups, class thresholds, or abstention thresholds after inspecting test outcomes creates post-selection bias. Apparently high accuracy can therefore reflect period mixing, class imbalance, or test-informed filtering rather than a reproducible predictive relationship.

Selective classification offers a conceptually appealing response to uncertainty. Instead of forcing a directional prediction for every event, a classifier can abstain when confidence is inadequate. However, abstention is useful only if confidence ranks future errors reliably. Its value must be assessed through coverage, selective risk, and the complete risk-coverage curve, not through the accuracy of a favorable test subset selected after outcomes are known. This distinction is particularly important under distribution shift, where calibrated probabilities from one period may cease to represent correctness probabilities in another.

This study addresses the following research question:

> Can structured corporate-action information support reliable out-of-time prediction of market-adjusted stock-price reactions, and does confidence-based selective classification preserve a useful risk-coverage trade-off under temporal distribution shift?

The paper makes four contributions. First, it develops a Vietnamese corporate-action data-construction pipeline that combines block-based deterministic parsing with a local Gemma fallback and rule-based validation. The LLM is limited to structured information extraction and is never used as a price predictor. Second, it defines an event-study dataset anchored to ticker-specific trading sessions and documents the complete lineage from articles to model-ready event windows. Third, it introduces a leakage-controlled chronological protocol in which model selection, probability calibration, classification thresholds, and abstention thresholds are fixed before the final test. Fourth, it evaluates selective prediction using coverage, selective risk, area under the risk-coverage curve (AURC), clustered confidence intervals, neutral-zone sensitivity, and rolling-origin analysis.

The revised evidence is deliberately more conservative than earlier exploratory experiments. The primary T+3 result indicates moderate ranking structure, but selective abstention does not improve the operating point because all final-test observations are retained. Longer-horizon results are weaker, and calibration often deteriorates after the temporal shift. The contribution is therefore an auditable framework and an empirical account of both predictive structure and its limitations, not a claim of universally accurate event prediction or investment profitability.

The remainder of the paper is organized as follows. Section 2 reviews event studies, financial event extraction, tabular prediction, selective classification, and calibration under shift. Section 3 describes data collection, hybrid extraction, event validation, price alignment, feature construction, target definition, and selective prediction. Section 4 presents the frozen experimental protocol. Section 5 reports the out-of-time results and robustness analyses. Section 6 discusses the implications. Sections 7 and 8 present limitations and conclusions, followed by reproducibility and AI-use declarations.

## 2. Related Work

### 2.1 Corporate actions and event-study methodology

Event studies evaluate whether security returns around an information event differ from an expected benchmark [1, 2]. The approach is closely connected to the semi-strong form of market efficiency, under which public information should be reflected in market prices [3]. In practice, dividend and ex-right effects may depart from a simple mechanical adjustment because of signaling, taxes, transaction costs, liquidity, investor clienteles, and market microstructure. Evidence from Vietnam also suggests that ex-dividend behavior is shaped by institutional features of the local market [4]. These findings motivate an empirical design that treats event reaction as heterogeneous rather than assuming one common response across all corporate actions.

The present study uses an event-study construction for prediction rather than causal estimation. The ex-right session is the event anchor, and outcomes are measured at fixed trading-session horizons. The abnormal return is market-adjusted by subtracting an equal-weighted market proxy. This is a practical benchmark given the available data, but it is not a conventional estimated market model with security-specific alpha and beta. Consequently, the results describe predictive association and out-of-time classification, not the causal effect of the corporate action.

### 2.2 Financial information extraction and local language models

Financial event extraction has traditionally used dictionaries, regular expressions, templates, and supervised sequence models. Deterministic rules are transparent and inexpensive but can be brittle when news layouts and wording vary. Supervised methods can generalize beyond templates but require manually annotated domain data. The Transformer architecture provides the foundation for modern sequence modeling and large language models [5]. More direct information-extraction research has examined schema-conditioned instruction data [17] and schema-driven extraction from heterogeneous tables [18]. These general information-extraction studies support explicit schemas, but they do not directly establish performance for financial-news event extraction and do not remove the need for domain validation. Lightweight open model families such as Gemma make local inference possible without transferring financial articles to a hosted provider [6].

Research focused directly on financial and economic text further demonstrates the domain-specific difficulty of event extraction. Jacobs and Hoste study fine-grained event triggers and arguments in business news and report a substantial gap from general-domain benchmarks [21]. Huang et al. formulate Chinese financial text-to-event extraction directly from raw text and introduce the manually annotated FINEED dataset together with a matrix-chunking method [22]. These studies motivate document- and domain-aware extraction, but their languages, event taxonomies, and evaluation settings differ from Vietnamese corporate-action extraction.

Financial NLP has also moved toward domain-specialized language models. BloombergGPT demonstrates large-scale language-model training on combined financial and general corpora for tasks including classification, named-entity recognition, and question answering [19]. The present framework differs in scope: it does not train a financial LLM and does not use generated text as a market signal. Instead, a small local model is constrained to fallback extraction, and the downstream predictor receives only validated structured fields.

LLM output is not automatically reliable. A model may omit fields, produce malformed JSON, confuse dates, or return values that are inconsistent with source text. The architecture in this paper therefore uses Gemma only as a fallback after deterministic parsing and subjects every returned record to schema, date, field, and economic validation. No extraction precision, recall, or F1 is reported because the repository does not contain a manually annotated gold set. Validation-status counts measure consistency with rules; they do not constitute ground-truth extraction accuracy.

### 2.3 Tabular financial prediction and temporal evaluation

Logistic Regression provides a regularized linear reference, Random Forest captures nonlinearities through bagged trees [7], and XGBoost learns regularized additive tree ensembles with row and feature subsampling [8]. These models are appropriate for mixed tabular data with nonlinear interactions and a sample size that is too small to justify a deep sequence predictor. XGBoost is treated as the central nonlinear model, but the evaluation does not assume that it must dominate every metric.

Financial machine learning requires special attention to time. Overlapping outcome windows can leak future information across adjacent partitions, while global preprocessing can transfer distributional information from the test period into training. Purged chronological evaluation addresses overlap by removing observations whose outcome windows cross a split boundary; an embargo adds a buffer around boundaries [9]. The current protocol further separates probability-calibration data from policy-selection data so that class and selection thresholds are not evaluated on the same observations used to fit the calibrator. Recent financial NLP evidence likewise documents performance degradation when temporally ordered financial text moves away from the training distribution [20], reinforcing the need for out-of-time rather than mixed-period evaluation.

### 2.4 Selective classification and calibration under shift

Selective classification augments a prediction function with a selection function that may reject an observation. Its central object is the risk-coverage trade-off: retaining fewer observations may reduce error if confidence correctly ranks prediction difficulty [10]. Later work operationalized this reject-option principle for modern classifiers [11]. A selective claim is incomplete unless it reports both the error among selected observations and the fraction of observations retained.

Probability calibration attempts to align predicted probabilities with empirical frequencies. Post-hoc methods can be useful in stationary settings [12], but uncertainty estimates and calibration can degrade under dataset shift [13]. This motivates the paper's separation between calibration-fit, policy-selection, and final-test periods. It also motivates reporting raw and calibrated Brier scores and expected calibration error (ECE) rather than assuming that calibration is beneficial.

## 3. Methodology

### 3.1 Framework overview

The framework converts financial news into validated event records, aligns those records with real market data, constructs leakage-controlled features and abnormal-return labels, fits tabular classifiers, and optionally abstains when a calibration-period confidence policy indicates insufficient certainty. The end-to-end flow is:

```text
CafeF financial news
    -> block-based rule extraction
    -> optional local Gemma fallback
    -> schema and economic validation
    -> trading-day event alignment
    -> event and pre-event feature construction
    -> market-adjusted multi-horizon labels
    -> chronological model fitting and calibration
    -> directional prediction or abstention
    -> reaction and reliability analysis
```

**Figure 1 placeholder.** Auditable rule-first event extraction and out-of-time prediction framework. The final diagram should visually distinguish source data, deterministic processing, LLM assistance, model training, frozen policy selection, and final-test evaluation.

All intermediate stages retain identifiers and source metadata. This makes it possible to trace a model row back to an event window and then to the extracted event and source article. The revision experiments do not crawl news, rerun extraction, invoke Gemma, or recollect prices; they operate on versioned artifacts generated by the data-construction pipeline.

### 3.2 News collection and input representation

CafeF articles are collected over the study period from 1 January 2020 to 20 May 2026. Listing pages associated with dividends, securities markets, and firms are traversed by publication date. Titles are filtered using corporate-action phrases such as "ex-right schedule," "dividend," "rights subscription," "additional issuance," "ex-right trading date," and "final registration date." Duplicate URLs are removed before article content is downloaded.

Each cached article record contains a title, source URL, publication date, summary when available, and raw text. The publication date supports article-level filtering and year inference for abbreviated Vietnamese dates. It is not treated as a reliable intraday timestamp. The final cache contains 1,596 non-empty articles and 1,596 corresponding listing records.

### 3.3 Rule-first event extraction

The rule parser operates on blocks rather than isolated sentences because CafeF ex-right schedules often use table-like or list-like layouts. New blocks are created at line breaks, bullets, semicolons, or patterns indicating a three-character ticker at the beginning of a row. Long buffers are bounded to prevent unrelated sections from being merged. When a block begins with a valid ticker, that value becomes the current ticker for the following local context. Context propagation stops when another ticker is encountered or when the article ends. This allows a ticker heading and its associated date or dividend description to be joined without assigning the ticker across unrelated firms.

Ticker recognition prioritizes explicit patterns such as `ABC:`, `Ma CK: ABC`, `(HOSE: ABC)`, `co phieu ABC`, and `ma chung khoan ABC`. Candidates are normalized to uppercase, exchange suffixes are removed, and three-character values are checked against the available price universe when that universe is supplied. Exchange names and common institutional abbreviations are excluded through a false-positive list. If the primary block has no ticker, recovery is restricted to the event description, a unique ticker in the title, or a unique ticker in the full article. Events without a ticker are not eligible for event-price matching.

Event type is recognized from explicit economic wording. Cash-dividend rules require dividend context together with monetary language. Stock-dividend rules require dividend and share language. A block containing both components is represented as `mixed_dividend`. Rights-subscription or additional-issuance wording maps to `rights_issue`. Unknown event types are not promoted into the rule-derived modeling set.

Date extraction uses labels rather than unrestricted date search. The ex-right date is taken preferentially from phrases equivalent to "ngay giao dich khong huong quyen," `GDKHQ`, or "ngay chot quyen." The record date is associated with "ngay dang ky cuoi cung" or `DKCC`, and the payment date is associated with payment or implementation wording. The parser accepts day-first Vietnamese formats using slashes, hyphens, dots, or textual month expressions. If the year is omitted, it is inferred from the publication date or an unambiguous year in the title or article. Unresolved years remain missing instead of being guessed.

Rates and monetary values are parsed according to Vietnamese conventions. A percentage such as 25% is normalized to 0.25. A value such as `2.500 dong/cp` is normalized to 2,500 Vietnamese dong per share. Rights ratios retain their explicit ratio representation. The output also includes a short evidence description, the source URL, and an extraction confidence field.

### 3.4 Gemma-assisted fallback

The extraction architecture is rule-first. Gemma is called only when the configured fallback policy identifies an incomplete or invalid rule-derived record, such as a missing ticker, unknown event type, absent ex-right date, event-specific required field failure, or critical validation error. It is not called for every article by default. This design limits inference cost and makes most records reproducible through deterministic code.

Before an LLM call, the article is reduced to its title and event-relevant sentences containing terms associated with dividends, rights, issuance, dates, ratios, payment, tickers, exchanges, or shares. The compact text is bounded at approximately 2,800 characters. Known source metadata are included, but no future return or price target is provided. The local provider uses an Ollama-compatible endpoint with deterministic generation settings (`temperature = 0`, `top_p = 0.2`). Responses are cached by model and article/policy context.

The model is instructed to return JSON only and to follow a fixed schema. Each event may contain `ticker`, `exchange`, `company_name`, `event_type`, `event_description`, `announcement_date`, `ex_right_date`, `record_date`, `payment_date`, `cash_dividend_rate`, `cash_dividend_per_share`, `stock_dividend_rate`, `rights_ratio`, `issue_price`, and `confidence`. Multiple firms produce multiple objects in an `events` array. Missing information is represented as null rather than fabricated. Markdown fences and surrounding text are removed by a balanced-JSON recovery parser when necessary.

The operational chain is therefore:

```text
Article -> rule parser -> required-field check
        -> relevant snippet and known fields -> local Gemma
        -> fixed JSON schema -> schema normalization
        -> date and economic validation -> valid / warning / invalid
```

Connection failures, timeouts, HTTP errors, malformed JSON, and missing response fields are logged explicitly. The pipeline falls back to deterministic extraction rather than terminating. Raw LLM output is never treated as ground truth and is never supplied directly to the price-prediction model.

### 3.5 Event validation and conservative date recovery

Validation enforces the allowed event taxonomy, ticker presence, ISO `YYYY-MM-DD` dates, and the temporal condition that the ex-right date cannot occur after the record date. Event-specific logic requires a cash-dividend amount or rate for cash events, a stock-dividend rate for stock events, and a rights ratio or issue price for rights issues. Extracted percentages and cash-per-share values are compared with explicit numeric values in the source text. Violations are retained in an audit field rather than silently erased.

Each event receives `valid`, `warning`, or `invalid` status. Missing ticker and missing ex-right date are serious warnings because they prevent price matching, while malformed dates, unsupported event types, and impossible date ordering are invalidating errors. Of 7,035 extracted rows, 2,453 are valid, 4,560 are warnings, and 22 are invalid under deterministic rules. The modeling path accepts valid and warning records only when the required ticker, date, and price-window conditions are ultimately satisfied.

Date recovery is intentionally conservative. Explicit GDKHQ dates in the ticker-local block receive the strongest status. If only a unique record date is available for the ticker, the recovery process may use the previous trading session from that ticker's price history and records the inference source and confidence. Article-level assignment is allowed only when the article contains one valid ticker and one unambiguous relevant date expression. Ambiguous multi-ticker and multi-date blocks are not recovered. The dataset preserves audit fields such as `ex_right_date_inferred`, `ex_right_date_source`, `ex_right_date_recovered`, and `date_recovery_confidence`.

No manually annotated extraction benchmark is available. The status counts above describe logical validation and data usability, not precision, recall, or F1 against human annotations. A blinded, stratified gold-set annotation is required before quantitative extraction-quality claims can be made.

### 3.6 Price data and event-window construction

Daily OHLCV data are collected from vnstock, with CafeF's historical JSON endpoint used only when vnstock fails for a ticker. The final price artifact contains 237,683 rows for 219 tickers: 236,543 rows from vnstock and 1,140 rows from the CafeF fallback. Every row is marked with `price_source`, and all `is_mock_price` flags are false. Duplicate ticker-date rows are absent.

The stored file provides one OHLCV series per ticker and date. It does not provide separate verified raw and adjusted closing prices or corporate-action adjustment factors. The study therefore uses the real series exactly as stored and does not claim robustness to raw-versus-adjusted price conventions. Constructing a synthetic alternate series would add unsupported assumptions.

For each event, the anchor session `a` is the validated ex-right date. Price data are normalized by ticker and date, sorted within ticker, and indexed by trading session. If the event date is not present in a ticker's calendar, the nearest subsequent trading day is used; if no subsequent session exists, the nearest preceding session is used. The adjustment direction is retained. Offsets such as `a-3` and `a+3` refer to ticker-specific trading sessions, not calendar days and not global DataFrame positions.

The event window stores closes at `a-10`, `a-5`, `a-3`, `a-1`, `a`, `a+1`, `a+3`, `a+5`, and `a+10`, together with selected volume observations. Missing optional offsets are retained as missing values. A row is eligible for a horizon only when the anchor close and the corresponding future close are available. The final event-window artifact contains 2,470 rows across 199 event-window tickers.

### 3.7 Prediction timestamp

The controlling prediction timestamp is after completion of the adjusted event-day trading session `a`. This timing is necessary because `close_a` and `volume_a` are model features. The framework is therefore not a pre-event, pre-open, intraday, or same-session pre-close predictor. No price or volume from `a+1` onward is included in the input matrix.

CafeF records contain publication dates but not consistently reliable intraday publication times. The framework does not claim that the corresponding article was necessarily observable before the event-session close; the operational timing is defined at daily resolution because reliable intraday publication timestamps are unavailable. This limitation prevents a defensible intraday deployment claim. The results should be interpreted as daily after-close event-conditioned prediction.

### 3.8 Feature construction and leakage prevention

The frozen `revision-safe-v1` policy contains 63 raw features before one-hot expansion, organized into six groups. Event-content variables describe event type, exchange, dividend or rights terms, extraction confidence, validation, and date provenance. Price and momentum variables include the event-session close, lagged closes, and pre-event returns over 1, 3, 5, and 10 trading sessions. Risk and liquidity variables summarize rolling returns, volatility, lagged or event-session volume, volume ratios, and abnormal volume. Event-economics variables capture dividend yield, normalized stock-dividend rate, and event size. Context variables cover market-relative pre-returns, pretrend regimes, calendar timing, and prior same-ticker event comparisons. For the latter, rows are ordered by ticker and event date; current event intensity is compared only with the shifted prior-event value and the shifted expanding mean of earlier events.

Ticker identity is excluded to reduce issuer memorization. Future closes and returns, abnormal outcome returns, and label columns are excluded, as are legacy scores based on whole-dataset quantiles. Numeric values are median-imputed, categorical values are most-frequent-imputed and one-hot encoded, and all preprocessing is fitted only on the relevant training partition.

### 3.9 Market-adjusted targets and neutral zone

Let `P_i,a` be the closing price of security `i` at the event anchor and `P_i,a+h` its close `h` trading sessions later. The stock return is

```text
R_i,h = P_i,a+h / P_i,a - 1.
```

Because the available price artifact does not contain a verified VNINDEX series, the market benchmark is an equal-weighted daily return proxy constructed from the real priced universe. Let `R_m,h` denote the compounded proxy return over the same sessions. The market-adjusted abnormal return is

```text
AR_i,h = R_i,h - R_m,h.
```

This is a market-adjusted return, not a security-specific market-model residual. It implicitly assumes that the equal-weighted priced universe is an adequate common benchmark over the short horizon. A conventional market model with an estimated alpha and beta remains future robustness work because no verified index series and no preregistered estimation window are available in the current revision. The present revision addresses this concern by explicitly qualifying the target construction and its assumptions rather than claiming equivalence to a conventional market model.

The binary target uses a symmetric neutral zone with the controlling threshold `tau = 0.01`:

```text
Y_i,h = 1          if AR_i,h >  tau,
Y_i,h = 0          if AR_i,h < -tau,
Y_i,h = neutral    if |AR_i,h| <= tau.
```

Neutral observations remain in the full dataset for descriptive reaction analysis but are excluded from binary fitting and evaluation. The 1% threshold was defined before final-test inspection; it was not chosen because it produced the most favorable result. A fixed sensitivity grid of 0%, 0.5%, 1%, 1.5%, and 2% is reported separately.

The experiment was designed around T+1, T+3, T+5, and T+10 trading-session outcomes. T+1 represents the immediate reaction, but learned-model evaluation is blocked under the frozen protocol because the authorized 2024 calibration partitions contain one class. T+3 is the primary short-term reaction horizon, T+5 approximates one trading week, and T+10 describes an extended response.

### 3.10 Prediction and selective output

For a feature vector `x`, the classifier produces a positive-class probability `p(x)` and a thresholded direction

```text
f(x) = 1[p(x) >= tau_c],
```

where the class threshold `tau_c` is selected on the calibration-policy partition by balanced accuracy. The calibrated confidence score is

```text
c(x) = max(p(x), 1 - p(x)).
```

The selection function is

```text
g(x) = 1[c(x) >= tau_s],
```

where `tau_s` is also chosen on the calibration-policy partition subject to minimum calibration-period coverage and sample constraints. The selective system returns `f(x)` when `g(x) = 1` and abstains otherwise. Final-test labels are not used to choose either threshold.

Coverage is the selected fraction,

```text
coverage = N_selected / N,
```

and selective risk is the error rate among selected observations,

```text
risk = errors_selected / N_selected.
```

Selective accuracy equals `1 - risk`. AURC summarizes the complete risk-coverage curve using the convention that lower values indicate more favorable selective behavior [10, 11]. A single selective accuracy must always be reported with coverage and selected sample count.

## 4. Experimental Design

### 4.1 Dataset accounting

Table 1 documents the complete lineage. Counts are not one-to-one because an article may contain several firms or event components, while records without usable tickers, dates, price anchors, or future closes cannot enter the modeling dataset.

**Table 1. Dataset lineage and final modeling artifacts.**

| Stage | Count | Interpretation |
|---|---:|---|
| CafeF articles | 1,596 | Non-empty cached article records |
| Extracted event rows | 7,035 | All rule-validation statuses |
| Valid / warning / invalid | 2,453 / 4,560 / 22 | Deterministic consistency status |
| Usable-status events | 7,013 | Valid or warning status |
| Events with parseable ex-right date | 3,154 | Before price-window eligibility |
| Event windows | 2,470 | Valid ticker/date/price anchor |
| T+1 non-neutral binary rows | 1,079 | Outside the 1% neutral zone |
| T+3 non-neutral binary rows | 1,682 | Outside the 1% neutral zone |
| T+5 non-neutral binary rows | 1,868 | Outside the 1% neutral zone |
| T+10 non-neutral binary rows | 2,107 | 72 further rows lack a T+10 outcome |
| Real OHLCV rows / tickers | 237,683 / 219 | vnstock plus CafeF fallback; no mock rows |

Semantic duplicate candidates remain a known issue. The audit groups records by the broad key ticker, ex-right date, and event type; membership in such a group does not establish literal duplication. Grouped records may arise from multiple source articles, repeated announcements, several components of one corporate action, or economically distinct records that share the same coarse key. The final artifacts contain zero duplicate event identifiers and zero duplicate price ticker-date rows. No semantic deduplication rule was introduced after final-test access because outcome-informed removal would alter the frozen dataset. Future work should preregister an article-event adjudication policy before a new evaluation period.

### 4.2 Chronological partitions, purge, and embargo

The evaluation has four chronological stages:

```text
Model fitting:               2020-01-01 to 2023-12-31
Probability calibration:     2024-01-01 to 2024-06-30
Policy threshold selection:  2024-07-01 to 2024-12-31
Frozen final test:           2025-01-01 to 2026-05-20
```

Hyperparameter selection uses expanding-window folds entirely within 2020-2023. Early 2024 fits a model-specific sigmoid calibrator. Late 2024 fixes the class threshold and the abstention threshold. The final test is used once for reporting and does not participate in model selection, feature selection, subgroup selection, neutral-zone choice, calibration, or threshold optimization.

Purging and embargo are applied at the relevant chronological partition boundaries. Purging is based on the maximum T+10 outcome horizon for all targets, ensuring that a retained pre-boundary label does not consume a price observation from the subsequent partition. The embargo covers two trading sessions. Removal counts and the latest outcome date are recorded per partition. Table 2 gives the final partition sizes after these operations and after horizon-specific neutral/missing-outcome filtering.

**Table 2. Final partition sizes by paper-facing horizon.**

| Horizon | Training | Calibration-fit | Calibration-policy | Final test | Evidence status |
|---|---:|---:|---:|---:|---|
| T+1 | 601 | 22 | 22 | 384 | Confirmatory protocol; learned models blocked |
| T+3 | 853 | 57 | 28 | 676 | Confirmatory revision-v1 |
| T+5 | 969 | 79 | 38 | 728 | Confirmatory revision-v1 |
| T+10 | 1,044 | 73 | 49 | 917 | Confirmatory revision-v1 |

### 4.3 Models and bounded selection

The comparison contains two naive baselines, two machine-learning baselines, and one central nonlinear model. The majority baseline always predicts the majority class observed in training. The event-prior baseline estimates a smoothed positive-class probability for each event type using training data only. Logistic Regression is the linear ML baseline, Random Forest is the bagged nonlinear ML baseline, and XGBoost is the central boosted-tree model.

**Table 3. Candidate configurations and selection procedure.**

| Model | Candidate settings | Common settings | Selection |
|---|---|---|---|
| Majority class | Training-majority class | No calibration or threshold search | Fixed from training labels |
| Event prior | Smoothing = 5 | Event-type prior learned on training only | Fixed baseline |
| Logistic Regression | `C` in {0.1, 1.0} | Balanced class weights; max iterations = 2,000 | Expanding-window training folds |
| Random Forest | Max depth in {6, 10} | 300 trees; min leaf = 5; balanced class weights | Expanding-window training folds |
| XGBoost | (180 trees, depth 2) or (300 trees, depth 3) | Learning rate 0.05; subsample 0.8; column sample 0.8; min child weight 3; L1 0.1; L2 2.0 | Expanding-window training folds |

All stochastic components use random seed 42. Preprocessing is embedded in the estimator pipeline. No model is chosen as the paper's preferred model based on final-test accuracy. At T+3, the selected settings are Logistic Regression with `C = 1.0`, Random Forest with 300 trees and depth 6, and XGBoost with 300 trees and depth 3. At T+5, they are Logistic Regression with `C = 0.1`, Random Forest with 300 trees and depth 6, and XGBoost with 300 trees and depth 3. T+10 uses Logistic Regression with `C = 0.1`, Random Forest with 300 trees and depth 6, and XGBoost with 180 trees and depth 2.

### 4.4 Calibration and policy selection

Sigmoid calibration is fitted separately for each learned model using calibration-fit observations only. Calibration-policy observations then determine `tau_c` by balanced accuracy and `tau_s` using calibrated confidence with minimum calibration-period coverage of 20% and at least 30 selected observations. These constraints apply during policy selection and do not guarantee the same coverage after temporal distribution shift.

If either authorized calibration partition contains one class, learned-model evaluation is blocked rather than repaired with a random split. This guard blocks all learned T+1 results. Only the corrected training-majority baseline is reported descriptively at T+1.

### 4.5 Metrics and statistical uncertainty

Overall evaluation reports accuracy, balanced accuracy, precision, recall, positive-class F1, ROC-AUC, PR-AUC, Brier score, and confusion matrix. Balanced accuracy and PR-AUC are emphasized because class prevalence varies sharply by horizon and year. Selective evaluation reports coverage, selected sample count, abstention rate, selective risk, selective accuracy, selective F1, selective ROC-AUC, and AURC.

Uncertainty is estimated with 500 fixed-seed percentile bootstrap replicates clustered by ticker. Cluster resampling preserves within-ticker dependence more appropriately than independently resampling event rows. Confidence intervals are retained even when wide. The paper does not interpret predictive accuracy as profitability; no transaction-cost-aware trading strategy is evaluated.

## 5. Results

### 5.1 Primary T+3 out-of-time comparison

Table 4 reports the primary final-test results. The majority baseline obtains the highest raw accuracy, 58.28%, because the positive prevalence is only 41.72%; however, it never identifies a positive event, so balanced accuracy is 0.5 and F1 is zero. This illustrates why accuracy alone is not sufficient.

Random Forest produces the strongest thresholded performance, with 56.21% accuracy, 60.67% balanced accuracy, and F1 of 0.6253. XGBoost obtains 54.59% accuracy, 59.28% balanced accuracy, and F1 of 0.6167. XGBoost has the strongest ranking metrics, with ROC-AUC of 0.6437 and PR-AUC of 0.5024, compared with 0.6277 and 0.4685 for Random Forest. Thus, XGBoost is not the leading model on every metric: Random Forest is stronger at the chosen class threshold, while XGBoost ranks observations more effectively across thresholds.

**Table 4. T+3 final-test results (`N = 676`, positive prevalence = 0.4172).**

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority class | 0.5828 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.4172 |
| Event prior | 0.4645 | 0.5245 | 0.4305 | 0.8865 | 0.5800 | 0.5382 | 0.4385 |
| Logistic Regression | 0.3328 | 0.3178 | 0.2148 | 0.2270 | 0.2211 | 0.3007 | 0.3963 |
| Random Forest | 0.5621 | 0.6067 | 0.4862 | 0.8759 | 0.6253 | 0.6277 | 0.4685 |
| XGBoost | 0.5459 | 0.5928 | 0.4759 | 0.8759 | 0.6167 | 0.6437 | 0.5024 |

Ticker-clustered intervals indicate substantial uncertainty. For Random Forest, the 95% intervals are approximately [0.4174, 0.6876] for accuracy, [0.5065, 0.6958] for balanced accuracy, [0.4355, 0.7601] for F1, and [0.3020, 0.6568] for PR-AUC. For XGBoost, the corresponding intervals are [0.4040, 0.6613], [0.5065, 0.6745], [0.4352, 0.7463], and [0.3227, 0.6842]. The lower balanced-accuracy bounds lie only slightly above 0.5, so the evidence supports modest predictive structure rather than a strong universal effect.

### 5.2 Comparison across horizons

Table 5 summarizes the confirmatory horizon comparison. T+1 learned models are unavailable because the frozen calibration partitions are single-class; its majority result is descriptive and does not establish learnability. T+3 provides the clearest confirmatory ranking signal. T+5 shows weak discrimination and unstable thresholded performance, while T+10 performs poorly across learned models, with ROC-AUC below 0.5.

**Table 5. Complete paper-facing final-test metrics.**

| Horizon | Model | N | Accuracy | Balanced accuracy | F1 | ROC-AUC | PR-AUC | Evidence status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| T+1 | Majority class | 384 | 0.5651 | 0.5000 | 0.0000 | 0.5000 | 0.4349 | Descriptive confirmatory baseline |
| T+1 | Learned models | 384 | - | - | - | - | - | Protocol-blocked |
| T+3 | Majority class | 676 | 0.5828 | 0.5000 | 0.0000 | 0.5000 | 0.4172 | Confirmatory baseline |
| T+3 | Event prior | 676 | 0.4645 | 0.5245 | 0.5800 | 0.5382 | 0.4385 | Confirmatory |
| T+3 | Logistic Regression | 676 | 0.3328 | 0.3178 | 0.2211 | 0.3007 | 0.3963 | Confirmatory |
| T+3 | Random Forest | 676 | 0.5621 | 0.6067 | 0.6253 | 0.6277 | 0.4685 | Confirmatory |
| T+3 | XGBoost | 676 | 0.5459 | 0.5928 | 0.6167 | 0.6437 | 0.5024 | Confirmatory |
| T+5 | Majority class | 728 | 0.6662 | 0.5000 | 0.0000 | 0.5000 | 0.3338 | Confirmatory baseline |
| T+5 | Event prior | 728 | 0.6277 | 0.4978 | 0.1610 | 0.5163 | 0.3417 | Confirmatory |
| T+5 | Logistic Regression | 728 | 0.4753 | 0.4604 | 0.3459 | 0.4514 | 0.3126 | Confirmatory |
| T+5 | Random Forest | 728 | 0.4299 | 0.5095 | 0.4673 | 0.5397 | 0.3629 | Confirmatory |
| T+5 | XGBoost | 728 | 0.4203 | 0.5105 | 0.4738 | 0.5212 | 0.3505 | Confirmatory |
| T+10 | Majority class | 917 | 0.6358 | 0.5000 | 0.0000 | 0.5000 | 0.3642 | Confirmatory baseline |
| T+10 | Event prior | 917 | 0.5878 | 0.4808 | 0.1330 | 0.4691 | 0.3505 | Confirmatory |
| T+10 | Logistic Regression | 917 | 0.5289 | 0.4716 | 0.2871 | 0.4513 | 0.3426 | Confirmatory |
| T+10 | Random Forest | 917 | 0.5049 | 0.4438 | 0.2433 | 0.3949 | 0.2971 | Confirmatory |
| T+10 | XGBoost | 917 | 0.5376 | 0.4388 | 0.1055 | 0.4287 | 0.3101 | Confirmatory |

At T+5, positive prevalence is 33.38%. The majority baseline consequently reaches 66.62% accuracy while retaining balanced accuracy of 0.5 and F1 of zero. XGBoost obtains 42.03% accuracy, 51.05% balanced accuracy, F1 of 0.4738, ROC-AUC of 0.5212, and PR-AUC of 0.3505. Random Forest is similarly weak, with 42.99% accuracy, 50.95% balanced accuracy, and ROC-AUC of 0.5397. The ticker-clustered XGBoost intervals are wide: approximately [0.3180, 0.5266] for accuracy, [0.4275, 0.5836] for balanced accuracy, [0.3207, 0.6045] for F1, and [0.2199, 0.5184] for PR-AUC. These results do not establish reliable one-week discrimination.

At T+10, XGBoost obtains 53.76% accuracy but only 43.88% balanced accuracy, F1 of 0.1055, and ROC-AUC of 0.4287. Random Forest and Logistic Regression are also below 0.5 ROC-AUC. The 63.58% majority accuracy is explained by class imbalance and has no positive-class recall. Predictive structure is therefore not stable across horizons.

**Figure 2 placeholder.** Confirmatory out-of-time discrimination at T+3, T+5, and T+10, with T+1 learned models marked as unavailable under the frozen calibration protocol.

#### Supplementary post-hoc T+7 analysis

T+7 was evaluated in a separately versioned amendment because the earlier manuscript design used a seven-session horizon and an intermediate comparison between T+5 and T+10 remained relevant for continuity. The amendment reused the frozen feature policy, chronological partitions, calibration procedure, and threshold-selection mechanics, but it was specified after the original final-test access. Its results are therefore supplementary post-hoc evidence, not part of the confirmatory horizon set.

On 857 final-test observations with positive prevalence of 34.66%, Random Forest obtains 41.07% accuracy, 53.88% balanced accuracy, F1 of 0.5294, and ROC-AUC of 0.5434; XGBoost obtains 41.77% accuracy, 54.73% balanced accuracy, F1 of 0.5358, and ROC-AUC of 0.5400. The frozen selective rules retain only 129 Random Forest observations (15.05% coverage) and 154 XGBoost observations (17.97% coverage), with selective accuracies of 68.22% and 66.23%, respectively. These narrow regions are exploratory: their low coverage and post-hoc status prevent them from supporting a stronger main claim, while the pooled metrics remain consistent with weak intermediate-horizon discrimination.

### 5.3 Selective prediction and risk-coverage behavior

Table 6 reports the Random Forest and XGBoost selective operating points fixed using late 2024. At T+3, the selection threshold is 0.5 and coverage is 100%. The system does not abstain, so selective accuracy equals overall accuracy and selective prediction provides no improvement at the primary horizon. The T+10 rules retain more than 92% of observations; this limited abstention does not repair weak ranking performance.

At T+5, the XGBoost confidence rule retains 556 of 728 observations, or 76.37% coverage. Selective risk is 56.12%, corresponding to 43.88% selective accuracy, while selective ROC-AUC is 0.5312. Random Forest retains all 728 observations and therefore has no selective benefit. The XGBoost ticker-clustered 95% interval for selective accuracy is approximately [0.3214, 0.5692], and its risk interval is [0.4308, 0.6786]. Thus, abstention at T+5 reduces coverage without producing a reliable accuracy improvement.

**Table 6. Selective prediction at frozen operating points.**

| Horizon | Model | Selection threshold | Coverage | Selected N | Selective risk | Selective accuracy | Selective F1 | Selective ROC-AUC | AURC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T+3 | Random Forest | 0.5000 | 1.0000 | 676 | 0.4379 | 0.5621 | 0.6253 | 0.6277 | 0.3284 |
| T+3 | XGBoost | 0.5000 | 1.0000 | 676 | 0.4541 | 0.5459 | 0.6167 | 0.6437 | 0.3615 |
| T+5 | Random Forest | 0.5000 | 1.0000 | 728 | 0.5701 | 0.4299 | 0.4673 | 0.5397 | 0.4451 |
| T+5 | XGBoost | 0.5783 | 0.7637 | 556 | 0.5612 | 0.4388 | 0.4507 | 0.5312 | 0.4419 |
| T+10 | Random Forest | 0.6926 | 0.9291 | 852 | 0.4624 | 0.5376 | 0.2566 | 0.4315 | 0.4056 |
| T+10 | XGBoost | 0.6741 | 0.9607 | 881 | 0.4438 | 0.5562 | 0.1011 | 0.4494 | 0.3760 |

**Figure 3 placeholder.** Full risk-coverage curves for Random Forest and XGBoost at T+3, T+5, and T+10. The final paper should display complete curves rather than highlighting only one selected point.

Overall, the clean out-of-time protocol does not show a consistent selective advantage. Confidence filtering does not abstain at T+3, reduces coverage without reliable improvement at T+5, and abstains minimally at T+10. This finding contrasts with exploratory test-selected subgroup results and demonstrates why final-test confidence thresholds must not be searched for favorable accuracy.

### 5.4 Probability calibration

Calibration is evaluated as a procedure, not assumed to be an improvement. Table 7 compares raw and post-sigmoid Brier score and ECE. At T+3, sigmoid calibration worsens both measures for all learned models. For XGBoost, Brier score rises from 0.2343 to 0.3051 and ECE rises from 0.1041 to 0.2716. At T+5, Logistic Regression improves from 0.4478 to 0.3091 in Brier score and from 0.4213 to 0.2629 in ECE, but Random Forest and XGBoost both deteriorate after calibration. At T+10, XGBoost ECE also worsens from 0.0262 to 0.1112.

**Table 7. Probability-calibration diagnostics.**

| Horizon | Model | Calibration-fit N | Raw Brier | Calibrated Brier | Raw ECE | Calibrated ECE |
|---|---|---:|---:|---:|---:|---:|
| T+3 | Logistic Regression | 57 | 0.3206 | 0.3929 | 0.3302 | 0.3545 |
| T+3 | Random Forest | 57 | 0.2302 | 0.3226 | 0.0702 | 0.2906 |
| T+3 | XGBoost | 57 | 0.2343 | 0.3051 | 0.1041 | 0.2716 |
| T+5 | Logistic Regression | 79 | 0.4478 | 0.3091 | 0.4213 | 0.2629 |
| T+5 | Random Forest | 79 | 0.2528 | 0.2735 | 0.1733 | 0.2160 |
| T+5 | XGBoost | 79 | 0.2525 | 0.2828 | 0.1622 | 0.2281 |
| T+10 | Logistic Regression | 73 | 0.4669 | 0.3445 | 0.4397 | 0.3196 |
| T+10 | Random Forest | 73 | 0.2482 | 0.2386 | 0.1584 | 0.1068 |
| T+10 | XGBoost | 73 | 0.2281 | 0.2424 | 0.0262 | 0.1112 |

The evaluation remains leakage-controlled because final-test outcomes were not used to repair calibration; however, the observed degradation indicates that the fitted calibrator did not transfer reliably out of time.

### 5.5 Neutral-zone sensitivity

The neutral-zone analysis uses a fixed T+3 XGBoost grid and does not replace the controlling 1% target. Increasing `tau` changes the binary sample size, class prevalence, and task definition. Table 8 shows that raw accuracy at 1.5% and 2% exceeds 61%, yet balanced accuracy remains approximately 0.5 and F1 is zero or nearly zero. The apparent accuracy increase therefore reflects a more imbalanced target rather than improved positive-class discrimination.

**Table 8. T+3 XGBoost neutral-zone sensitivity.**

| Neutral zone | Binary N | Excluded neutral | Positive prevalence | Final-test N | Accuracy | Balanced accuracy | F1 | ROC-AUC | PR-AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0% | 2,470 | 0 | 0.4745 | 1,060 | 0.4953 | 0.4743 | 0.1039 | 0.4939 | 0.4422 |
| 0.5% | 1,968 | 502 | 0.4419 | 774 | 0.4419 | 0.5000 | 0.6129 | 0.6403 | 0.5089 |
| 1.0% | 1,682 | 788 | 0.4172 | 676 | 0.5459 | 0.5928 | 0.6167 | 0.6437 | 0.5024 |
| 1.5% | 1,454 | 1,016 | 0.3875 | 578 | 0.6125 | 0.5000 | 0.0000 | 0.3903 | 0.3170 |
| 2.0% | 1,176 | 1,294 | 0.3850 | 439 | 0.6128 | 0.5037 | 0.0556 | 0.6321 | 0.4811 |

The 0.5% row requires particular care. Under this target definition, calibration-policy selection fixed the classification threshold at `tau_c = 0.10`; on the final test, this operating point classified every observation as positive, giving recall of 1.0 and precision equal to the positive prevalence of 0.4419. Accuracy therefore also equals 0.4419, balanced accuracy is 0.5, and F1 is 0.6129. The ROC-AUC of 0.6403 describes probability ranking before thresholding and does not imply that the selected threshold separates both classes. This contrast illustrates why ranking and thresholded metrics must be interpreted jointly under temporal shift.

The sensitivity results demonstrate that neutral-zone choice affects both economic meaning and statistical difficulty. They also reinforce the need to report prevalence, balanced accuracy, F1, and PR-AUC alongside accuracy.

### 5.6 Temporal distribution shift

Rolling-origin T+3 evaluation provides direct evidence of temporal instability. The positive prevalence changes from 8.0% in 2024 to 16.60% in 2025 and 55.07% in 2026. ROC-AUC declines from 0.7079 in 2024 to 0.5050 in 2025 and 0.4875 in 2026. Calibrated ECE is 0.2267, 0.0752, and 0.3896, respectively. The 2024 result has only eight positive observations among 100 test cases, so its high accuracy and ROC-AUC should not be overinterpreted.

**Table 9. Rolling-origin T+3 XGBoost results.**

| Test year | Train N | Test N | Positive prevalence | Accuracy | Balanced accuracy | F1 | ROC-AUC | PR-AUC | Calibrated ECE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2024 | 747 | 100 | 0.0800 | 0.7300 | 0.4538 | 0.0690 | 0.7079 | 0.1521 | 0.2267 |
| 2025 | 853 | 235 | 0.1660 | 0.5362 | 0.5063 | 0.2483 | 0.5050 | 0.2090 | 0.0752 |
| 2026 | 958 | 434 | 0.5507 | 0.4724 | 0.5124 | 0.1965 | 0.4875 | 0.5477 | 0.3896 |

![Rolling-origin T+3 results](paper_revision_final/figures/rolling_origin_tplus3.png)

**Figure 4.** Rolling-origin T+3 performance and label prevalence. Changes in prevalence, discrimination, and calibration indicate substantial temporal distribution shift.

The yearly pattern separates class balance, ranking, and calibration effects. In 2024, ROC-AUC reaches 0.7079, but only eight of 100 observations are positive; accuracy of 0.7300 therefore coexists with balanced accuracy below 0.5 and F1 of 0.0690. In 2025, prevalence rises to 16.60%, ranking falls to chance level, and ECE improves to 0.0752. By 2026, the positive class becomes the majority at 55.07%; PR-AUC rises to 0.5477, approximately the prevalence baseline, while ROC-AUC is 0.4875 and ECE deteriorates to 0.3896. The apparent PR-AUC increase is thus largely associated with prevalence reversal rather than stronger discrimination, and the three years show that ranking quality and probability calibration can move independently.

Feature-distribution diagnostics support the same conclusion. Relative to training, several calibration-period variables exhibit large standardized mean differences, including event quarter, event month, cash-dividend rate, and price-level variables. The final-test period also differs in event composition, date-source metadata, price levels, volume, and pretrend indicators. Thus, temporal instability is not merely inferred from model performance; it is visible in both labels and predictors.

**Table 10. Largest standardized mean differences by magnitude relative to training.**

| Comparison period | Feature | SMD |
|---|---|---:|
| Calibration 2024 | Event quarter | 1.1442 |
| Calibration 2024 | Event month | 1.0744 |
| Calibration 2024 | Cash-dividend rate | 0.9800 |
| Calibration 2024 | Close at `a-3` | 0.8443 |
| Final test 2025+ | Extraction confidence | 1.8960 |
| Final test 2025+ | Event month | -0.8265 |
| Final test 2025+ | Stock-dividend rate | 0.7749 |
| Final test 2025+ | Close at `a-10` | 0.6764 |

The sign indicates the direction of the standardized shift and the magnitude indicates its size. No formal SMD cutoff was preregistered, so the table is descriptive rather than a pass-fail drift test. The full feature-level diagnostic is retained in the supplementary artifacts.

## 6. Discussion

### 6.1 Predictive structure exists, but it is modest

The primary T+3 result contains measurable ranking structure. XGBoost ROC-AUC of 0.6437 and PR-AUC of 0.5024 exceed the non-informative and prevalence baselines, although the clustered uncertainty remains substantial. Random Forest balanced accuracy of 0.6067 and F1 of 0.6253 show that nonlinear event and market features can separate part of the positive class at a fixed threshold. The intervals remain wide, and raw accuracy does not exceed the majority baseline. The evidence therefore supports modest predictive association, not a general-purpose directional forecasting system.

This distinction matters economically. The target is a +/-1% market-adjusted movement after the event-session close, not a direct estimate of profit. Prediction metrics do not account for executable prices, bid-ask spreads, taxes, transaction costs, position sizing, overlapping events, market impact, or risk-adjusted portfolio performance. The model should be viewed as an event-reaction research tool until a separately specified trading evaluation is performed.

### 6.2 Signal depends on the prediction horizon

Performance is not monotonic in `h`. T+3 provides the clearest confirmatory discrimination. T+5 learned-model ranking remains near chance, and T+10 is below chance on ROC-AUC for all learned models. This pattern is consistent with event information decaying, being overwhelmed by unrelated news, or interacting differently with changing market conditions as the horizon expands.

### 6.3 Confidence-based abstention does not guarantee robustness

Selective prediction is a hypothesis evaluated by this study, not a demonstrated improvement. At T+3, the calibration-policy threshold retains every final-test observation. At T+5, XGBoost retains 76.37% coverage but selected risk remains 56.12%, while Random Forest retains the full sample. At T+10, abstention is too limited to address weak ranking. The complete AURC values do not establish consistent selective behavior across confirmatory horizons.

The likely explanation is that probability confidence does not fully capture event predictability under shift. A model can be confident because an observation resembles its training distribution without being correct in a later market regime. Conversely, calibration fitted on a small earlier period may compress or expand probabilities in a way that no longer corresponds to final-test correctness. The empirical deterioration in Brier score and ECE for several models supports this interpretation.

### 6.4 Temporal distribution shift is a central empirical finding

The rolling-origin results show that the prediction problem itself changes. Positive prevalence rises sharply by 2026, while ROC-AUC and calibration vary by year. This affects accuracy, threshold behavior, and abstention. A class threshold that balances sensitivity and specificity in late 2024 need not preserve the same operating point in 2026. Likewise, an abstention threshold satisfying a minimum calibration-period coverage may produce much lower final-test coverage.

These observations help explain why random splits and test-selected subgroups produced stronger legacy results. Mixing years allows the model to learn from later regimes and makes train and test distributions more similar. Searching subgroup rules on evaluation outcomes compounds the optimism. The revised chronological protocol produces lower but more credible estimates of future-period performance.

### 6.5 Implications for event-based financial ML

The framework remains useful even though selective prediction is not consistently successful. It provides a reproducible pipeline for transforming difficult Vietnamese corporate-action text into auditable event records and for aligning those records with ticker-specific market data. It also demonstrates that reliability analysis should be part of model evaluation rather than an afterthought. Coverage, risk, calibration, and temporal drift reveal weaknesses that accuracy alone conceals.

For practical research, the result suggests three priorities. First, event-extraction quality should be measured against a human gold set so upstream uncertainty can be separated from financial unpredictability. Second, benchmark and price conventions should be verified so abnormal-return definitions can be tested more rigorously. Third, any adaptive or regime-aware method should be evaluated on a newly locked future period rather than tuned on the existing final test.

## 7. Limitations

The study has several limitations. First, no manually annotated gold set exists for event extraction. Deterministic validation detects schema and consistency errors but cannot measure whether all source events were found or whether every extracted field is correct. The relative quality of rule-only and Gemma-assisted extraction is therefore unknown.

Second, the benchmark is an equal-weighted return proxy from the real priced universe rather than a verified VNINDEX total-return series. The abnormal return is a market-adjusted difference, not a conventional market-model residual with estimated alpha and beta. A verified benchmark and preregistered pre-event estimation window are needed for market-model robustness.

Third, the stored price artifact does not expose independently verified raw and adjusted OHLCV series. The study cannot determine whether corporate-action adjustments are handled consistently across both data providers, and it does not fabricate an alternative series. A dual-source raw-versus-adjusted comparison remains necessary.

Fourth, semantic duplicate candidates are common. Unique event identifiers prevent literal row duplication, but repeated ticker-date-event combinations may correspond to repeated news coverage or multiple components. Removing them after observing outcomes would create a new protocol. Future work should define an article-event adjudication rule before accessing a new test period.

Fifth, publication dates lack reliable intraday timestamps. Because event-session close and volume are features, the controlling interpretation is after-close prediction. The framework cannot claim that all information and features were available for an intraday or pre-close decision.

Sixth, T+1 learned models are blocked because the authorized calibration partitions are single-class. The calibration sets are generally small and non-stationary, limiting both sigmoid calibration and abstention-threshold estimation. Redesigning these partitions now would be test-informed; a future protocol should use a larger calibration history or a prespecified alternative.

Seventh, the dataset covers one emerging market and the period from 2020 to 20 May 2026. Market rules, investor composition, liquidity, and information diffusion may limit external validity. The large change in 2026 class prevalence also shows that the final period is not homogeneous.

Finally, the study evaluates classification, not investment performance or causal impact. It does not include portfolio construction, transaction costs, slippage, taxes, liquidity constraints, or risk-adjusted returns. No causal language or profitability claim should be inferred from the reported metrics.

## 8. Conclusion

This paper presented a hybrid event-extraction and out-of-time prediction framework for Vietnamese corporate actions. A block-based rule parser extracts ticker-local event information from CafeF articles, a local Gemma model assists only when rule-derived records are incomplete, and deterministic checks validate schema, dates, and event economics. Validated events are aligned with real vnstock and CafeF OHLCV data to form ticker-specific trading-session windows. The modeling stage uses a frozen leakage-safe feature policy, market-adjusted abnormal-return targets, a predefined neutral zone, purged chronological partitions, separate calibration and policy-selection periods, and a final out-of-time test.

The main T+3 experiment reveals modest predictive structure. Random Forest performs more strongly on thresholded balanced accuracy and F1, while XGBoost has stronger ROC-AUC and PR-AUC. The signal is weak at T+5 and does not remain stable at T+10. Confidence-based abstention does not consistently improve reliability: it selects every T+3 observation, reduces T+5 coverage without reliable accuracy improvement, and has little effect at T+10. Calibration also fails to transfer consistently into the final period.

The principal empirical conclusion is that temporal instability is central to corporate-action reaction prediction. Label prevalence, feature distributions, discrimination, and calibration change materially across years. A defensible system must therefore report when it abstains, how much coverage it retains, and how performance evolves over time. The final output should be interpreted as an uncertainty-aware event-reaction signal, not a universal stock-direction predictor.

Future work should create a blinded extraction gold set, acquire a verified VNINDEX and independently identified raw and adjusted prices, preregister a market-model estimation window, define semantic deduplication before evaluation, enlarge calibration data, and collect a genuinely new locked out-of-time sample. Sector-aware and regime-adaptive models may then be tested without reusing the existing final period for hypothesis discovery.

## Reproducibility Statement

The controlling experiment is `revision-v1-clean-20260826-r2`, using dataset versioning with recorded hashes, feature policy `revision-safe-v1`, random seed 42, a 1% neutral zone, purging based on the maximum T+10 outcome horizon, and a two-session embargo at relevant partition boundaries. Training covers 2020-2023, early 2024 is reserved for sigmoid calibration, late 2024 fixes class and abstention thresholds, and the final test covers 1 January 2025 to 20 May 2026. Hyperparameters are selected through expanding windows within the training period, and uncertainty uses 500 ticker-clustered bootstrap replicates.

Full dataset hashes, experiment manifests, split audits, model configurations, metric files, and automated temporal and leakage checks are retained in the supplementary repository artifacts. Exploratory random-split, subgroup, and replaced-horizon results are versioned separately and are not treated as confirmatory evidence.

## AI Declaration

During manuscript preparation, OpenAI ChatGPT was used for language refinement, document restructuring, and programming assistance. A local Gemma model was used within the research pipeline only as a fallback tool for converting unstructured Vietnamese financial text into a predefined event schema. Neither language model was used to generate stock-price predictions, labels, experimental outcomes, or investment recommendations. The research design, data definitions, evaluation protocol, quantitative analysis, interpretation, and final scientific claims remain the responsibility of the authors.

## References

1. Brown, S.J., Warner, J.B.: Using daily stock returns: The case of event studies. *Journal of Financial Economics* 14(1), 3-31 (1985). https://doi.org/10.1016/0304-405X(85)90042-X

2. MacKinlay, A.C.: Event studies in economics and finance. *Journal of Economic Literature* 35(1), 13-39 (1997).

3. Fama, E.F.: Efficient capital markets: A review of theory and empirical work. *Journal of Finance* 25(2), 383-417 (1970). https://doi.org/10.2307/2325486

4. Tran, Q.T.: Dividend capture on the ex-dividend day: Evidence from the Vietnamese stock market. *Asian Academy of Management Journal of Accounting and Finance* 13(2), 69-94 (2017).

5. Vaswani, A., Shazeer, N., Parmar, N., et al.: Attention is all you need. In: *Advances in Neural Information Processing Systems 30* (2017).

6. Gemma Team: Gemma: Open models based on Gemini research and technology. arXiv:2403.08295 (2024). https://doi.org/10.48550/arXiv.2403.08295

7. Breiman, L.: Random forests. *Machine Learning* 45(1), 5-32 (2001). https://doi.org/10.1023/A:1010933404324

8. Chen, T., Guestrin, C.: XGBoost: A scalable tree boosting system. In: *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 785-794 (2016). https://doi.org/10.1145/2939672.2939785

9. Lopez de Prado, M.: *Advances in Financial Machine Learning*. Wiley, Hoboken (2018).

10. El-Yaniv, R., Wiener, Y.: On the foundations of noise-free selective classification. *Journal of Machine Learning Research* 11(53), 1605-1641 (2010).

11. Geifman, Y., El-Yaniv, R.: Selective classification for deep neural networks. In: *Advances in Neural Information Processing Systems 30* (2017).

12. Guo, C., Pleiss, G., Sun, Y., Weinberger, K.Q.: On calibration of modern neural networks. In: *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70, 1321-1330 (2017).

13. Ovadia, Y., Fertig, E., Ren, J., et al.: Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. In: *Advances in Neural Information Processing Systems 32* (2019).

14. Platt, J.C.: Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In: *Advances in Large Margin Classifiers*, pp. 61-74. MIT Press (1999).

15. CafeF: Vietnamese financial news and historical market-data portal. https://cafef.vn/ (accessed 27 August 2026).

16. vnstock: Open-source Python interface for Vietnamese financial market data. https://github.com/thinh-vu/vnstock (accessed 27 August 2026).

17. Gui, H., Yuan, L., Ye, H., Zhang, N., Huang, M., Xu, X., Xie, X., Chen, H.: IEPile: Unearthing large-scale schema-based information extraction corpus. In: *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, pp. 127-146 (2024). https://doi.org/10.18653/v1/2024.acl-short.13

18. Bai, F., Du, L., Ren, Y., Zhang, M., Zhao, S., Han, M.: Schema-driven information extraction from heterogeneous tables. In: *Findings of the Association for Computational Linguistics: EMNLP 2024*, pp. 10252-10273 (2024). https://doi.org/10.18653/v1/2024.findings-emnlp.600

19. Wu, S., Irsoy, O., Lu, S., Dabravolski, V., Dredze, M., Gehrmann, S., Kambadur, P., Rosenberg, D., Mann, G.: BloombergGPT: A large language model for finance. arXiv:2303.17564 (2023). https://doi.org/10.48550/arXiv.2303.17564

20. Guo, Y., Hu, C., Yang, Y.: Predict the future from the past? On the temporal data distribution shift in financial sentiment classifications. In: *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, pp. 1029-1038 (2023). https://doi.org/10.18653/v1/2023.emnlp-main.64

21. Jacobs, G., Hoste, V.: Extracting fine-grained economic events from business news. In: *Proceedings of the 1st Joint Workshop on Financial Narrative Processing and MultiLing Financial Summarisation*, pp. 235-245. COLING, Barcelona, Spain (Online) (2020). https://aclanthology.org/2020.fnp-1.36/

22. Huang, Y., Hu, N., Li, K., Wang, N., Lin, Z.: Extracting financial events from raw texts via matrix chunking. In: *Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)*, pp. 7035-7044. ELRA and ICCL, Torino, Italia (2024). https://aclanthology.org/2024.lrec-main.617/

<!-- INTERNAL EDITORIAL NOTES: remove this block from the rendered manuscript.

---

### Notes for LaTeX Conversion

1. Replace author, affiliation, correspondence, and venue-policy placeholders before submission.
2. Convert the four figure references to the target venue's figure environment and use the repository PNG files where indicated.
3. Convert Markdown equations to numbered LaTeX equations if the venue requires cross-references.
4. Keep T+7 outside the abstract and main confirmatory tables; if retained, label it as supplementary post-hoc evidence.
5. Do not merge legacy random-split, test-selected subgroup, LightGBM, or replaced-horizon results into this draft.
6. Verify the venue's AI-disclosure wording and page limit before final typesetting.

-->
