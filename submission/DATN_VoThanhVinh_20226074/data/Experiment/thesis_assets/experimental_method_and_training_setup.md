# Experimental Methodology and Training Setup Notes

This document summarizes the experimental methodology and model-training setup used in the current thesis implementation. It is written as a thesis-oriented reference document and is organized according to the two relevant chapters in the LaTeX report:

- Chapter 3: Research Methodology
- Chapter 5: Experimental Setup

The empirical data period used throughout the final experiments is from **01/01/2020 to 20/05/2026**. This date range applies to the collected CafeF corporate-action news, the validated ex-right event records, and the corresponding real OHLCV price data used for event-window construction.

The central methodological principle is selective event-based prediction. The system does not assume that every corporate action produces a predictable stock-price response. Instead, the pipeline first constructs validated event-price samples, then evaluates whether predictive signal is concentrated in specific event types, market regimes, or high-signal subsets.

---

## Chapter 3: Research Methodology

### 3.1 Research Design

The research follows an experimental event-study design combined with supervised machine learning. The main object of prediction is the short- or medium-term stock-price reaction after a corporate action event, anchored at the validated ex-right trading date. The research framework transforms unstructured financial news into structured event records, links those events to real historical price data, constructs leakage-controlled event windows, engineers financial and event-specific features, and trains classification models to predict the sign of post-event abnormal return.

The overall pipeline is:

Financial News  
→ Rule-based / LLM-assisted Event Extraction  
→ Event Validation  
→ Real Price Collection  
→ Event Window Construction  
→ Feature Engineering  
→ Abnormal-return Labeling  
→ Model Training and Evaluation  
→ Selective Prediction and Reaction Analysis

The framework is deliberately modular. Event extraction, event validation, price collection, feature construction, labeling, and model training are implemented as separate components so that each stage can be inspected and improved without changing the whole pipeline.

The research design is divided into three phases.

**Phase I: Data Acquisition and Event Construction.**  
This phase collects CafeF financial news articles, extracts corporate action events, validates extracted fields, and links valid or usable events to real OHLCV price data. The event extraction pipeline combines deterministic rules with local LLM fallback. The LLM is not used as a price predictor; it is only used to convert unstructured Vietnamese financial text into structured event fields when the rule-based extractor is insufficient.

**Phase II: Event-Based Learning and Prediction.**  
This phase builds the supervised learning dataset. For each validated event, the system anchors the event at the adjusted ex-right trading date and constructs event windows around that date. It then creates pre-event, event-specific, market-context, and volume-related features. Labels are based on future stock returns and abnormal returns at several horizons, including T+1, T+3, T+7, and T+10 trading sessions.

**Phase III: Selective Prediction and Interpretation.**  
This phase evaluates whether predictive signal is uniformly distributed or concentrated in specific subsets. The final interpretation is not that the model predicts all events well. Instead, the evidence supports a selective prediction framework: the model performs better in some event-market regimes, while all-event prediction remains noisy.

### 3.2 Data Collection Method

The news data source is CafeF, a Vietnamese financial news portal with extensive coverage of listed firms, dividend announcements, ex-right schedules, rights issues, and related corporate actions. Articles are collected by date range and filtered using event-related keywords, including terms associated with ex-right dates, record dates, cash dividends, stock dividends, rights offerings, and additional share issuance.

The final research data period is **01/01/2020 to 20/05/2026**. This period provides a balance between historical depth, data availability, and consistency of Vietnamese equity-market price data.

The final article collection contains approximately 1,596 CafeF articles. These articles are transformed into structured event records through the extraction and validation pipeline.

### 3.3 Event Extraction Method

The event extraction module uses a hybrid rule-first and LLM-fallback strategy.

**Rule-based extraction.**  
The rule-based extractor is applied first. It identifies ticker symbols, event types, ex-right dates, record dates, payment dates, dividend rates, stock dividend rates, rights ratios, and issue prices using Vietnamese financial text patterns. The extractor was improved to process article blocks and rows rather than isolated sentences only. This is important because CafeF ex-right schedule articles often list several tickers in a table-like format where the ticker, event details, and dates appear in the same block.

Ticker detection uses a Vietnamese ticker pattern and validates candidate tickers against the available ticker universe from price data. Context propagation is used within a block: once a ticker is detected, subsequent event-related sentences in the same block can inherit that ticker until a new ticker is encountered.

**LLM-assisted fallback extraction.**  
When rule-based extraction cannot produce a sufficiently complete event record, the pipeline can call a local Gemma-based LLM provider. The LLM receives a compact event-relevant snippet rather than the full article when possible. It is instructed to return a strict JSON schema. The LLM is used only for information extraction, not price prediction or financial forecasting.

The final extraction pipeline is hybrid:

- `llm_policy = never`: rule-based only
- `llm_policy = fallback`: rule-based first, LLM only for difficult articles
- `llm_policy = always`: LLM for all articles, used only for small tests because it is slow

The final experiments rely on cached and validated extracted events; no model training step re-crawls or re-extracts news.

### 3.4 Event Schema and Validation

Each event is represented using a structured schema. The key fields include:

- ticker
- event_type
- company_name
- announcement_date
- ex_right_date
- record_date
- payment_date
- cash_dividend_rate
- cash_dividend_per_share
- stock_dividend_rate
- rights_ratio
- issue_price
- confidence
- validation_status
- validation_errors

The event type is normalized into categories such as cash dividend, stock dividend, rights issue, public offering, mixed event, and unknown. Validation checks ensure that event types are valid, dates are parseable, dividend rates are normalized, and the relationship between ex-right date and record date is plausible.

A key improvement in the final pipeline was the recovery of ticker and ex-right-date information. Earlier intermediate datasets suffered from many events without tickers or parseable event dates. The final validated event set eliminates missing tickers and substantially improves ex-right-date coverage. Events without a usable ex-right date cannot be linked to price windows and are excluded from the final supervised learning dataset.

### 3.5 Real Price Data Collection

The final price data are real OHLCV observations, not mock or synthetic data. The primary price source is `vnstock`, with CafeF used as a fallback for missing tickers. The price data include:

- ticker
- date
- open
- high
- low
- close
- volume
- price_source
- is_mock_price

The final real-price dataset contains approximately 237,683 price rows across 219 tickers. The `is_mock_price` flag is false for the final training data. Synthetic or mock prices are explicitly excluded from model training.

### 3.6 Event Window Construction

The event anchor is the validated ex-right date. If the ex-right date is not a trading day, the pipeline adjusts it to the nearest appropriate trading day, normally the next available trading session when possible. The adjusted date is stored as `adjusted_event_date`.

For each event, the event window stores prices and volumes around the event anchor:

- T-10, T-5, T-3, T-1
- T
- T+1, T+3, T+5, T+7, T+10

The window is constructed per ticker, sorted by trading date, and indexed by trading-session offset rather than calendar-day offset. This avoids incorrect joins when weekends or market holidays occur.

For a sample to be usable at horizon T+h, the minimum requirements are:

- ticker exists in the real price data
- ex-right date is parseable or recoverable
- adjusted event date is found in the ticker-specific price series
- close price at T is available
- close price at T+h is available

Other window features may be missing and are handled later by model preprocessing.

### 3.7 Feature Engineering Method

The feature engineering module combines event-level, price-based, volume-based, and market-context features. The main feature groups are:

**Event features**

- event_type
- cash_dividend_rate
- cash_dividend_per_share
- stock_dividend_rate
- rights_ratio
- issue_price
- dividend_yield
- rights_issue_discount
- event_size_score
- event-specific binary indicators

**Pre-event price and trend features**

- pre_return_1d
- pre_return_3d
- pre_return_5d
- pre_return_10d
- rolling mean return
- rolling volatility
- bullish_pretrend
- bearish_pretrend
- sideways or market-regime indicators

**Volume and liquidity features**

- volume ratio before the event
- abnormal volume
- volume spike ratio
- rolling volume z-score

**Event-reaction learning features**

- event-specific strength scores
- rights attractiveness score
- dilution pressure score
- event type and market-regime interactions
- dividend yield and pre-return interactions

**Historical context features**

- historical event win rate by ticker and event type
- historical average abnormal reaction by ticker or event category, computed only from prior events to avoid leakage

The feature design explicitly prevents target leakage. The following variables are not used as model inputs:

- close_a_plus_1
- close_a_plus_3
- close_a_plus_5
- close_a_plus_7
- close_a_plus_10
- post-event returns
- stock_return_h
- abnormal_return_h
- label variables

Future prices and returns are used only for label construction and reaction analysis.

### 3.8 Labeling Method

The label is based on post-event abnormal return. For a horizon h:

`stock_return_h = close[T+h] / close[T] - 1`

`abnormal_return_h = stock_return_h - market_return_h`

The market return is computed from the available market benchmark or from a market proxy constructed from the real-price universe when a direct benchmark series is unavailable.

A neutral zone is used to reduce noisy labels. With a 1% neutral threshold:

- label = 1 if abnormal_return_h > +1%
- label = 0 if abnormal_return_h < -1%
- neutral if -1% <= abnormal_return_h <= +1%

Neutral samples are kept in the full analytical dataset but excluded from binary classification training. This design reduces the influence of very small price moves that are likely dominated by market microstructure noise, bid-ask effects, or non-event-related market movements.

The main horizons evaluated are:

- T+1: first trading session after the adjusted ex-right date
- T+3: third trading session after the adjusted ex-right date
- T+7: seventh trading session after the adjusted ex-right date
- T+10: tenth trading session after the adjusted ex-right date

All horizons are anchored at the adjusted ex-right trading date, not the news publication date.

### 3.9 Selective Prediction Methodology

All-event prediction is intentionally treated as a difficult baseline because corporate action events are heterogeneous. Different event types, payout structures, market conditions, and pre-event price regimes can lead to different reactions.

The selective prediction layer classifies event regimes into:

- high_signal
- medium_signal
- low_signal

If an event belongs to a low-signal regime, the system may abstain from prediction. If the event belongs to a validated high-signal regime, the system outputs a predicted direction, probability, confidence group, expected accuracy group, and reason.

This design avoids overclaiming. The research does not claim that the model predicts all events with high accuracy. Instead, it shows that predictive signal can be concentrated in specific event-market regimes.

---

## Chapter 5: Experimental Setup

### 5.1 Data Period and Final Dataset

The final experiments use data from **01/01/2020 to 20/05/2026**. The dataset combines CafeF corporate-action news, validated event records, and real OHLCV price data from vnstock and CafeF fallback.

The final pipeline produces the following key datasets:

- event windows around the adjusted ex-right trading date
- abnormal-return full datasets containing neutral samples
- abnormal-return binary datasets excluding neutral samples
- horizon-specific datasets for T+1, T+3, T+7, and T+10 experiments

The primary T+3 abnormal-return binary dataset contains 1,682 samples. Its label distribution is:

- negative: 1,004 samples
- positive: 678 samples

The T+1 binary dataset used in the expanded short-term experiments contains 1,079 samples. The T+7 binary dataset contains 2,015 samples, and the T+10 binary dataset contains 2,107 samples.

### 5.2 Hardware and Software Environment

The experiments are designed to run on a standard CPU-only laptop. The implementation uses Python with standard data science libraries:

- pandas and NumPy for data manipulation
- scikit-learn for preprocessing, logistic regression, random forest, and metrics
- XGBoost for the main gradient boosting model
- LightGBM as an additional gradient boosting baseline
- vnstock for primary Vietnamese stock price collection
- requests and BeautifulSoup/pandas fallback logic for CafeF price retrieval

No deep learning model is used for price prediction. The local Gemma LLM is used only in the extraction stage, and the final training experiments use the already extracted and validated structured dataset.

### 5.3 Models Trained

Four classifiers are compared:

**Logistic Regression.**  
This is the linear baseline. It tests whether the engineered features contain a linearly separable signal.

**Random Forest.**  
This is a nonlinear bagging-based tree ensemble. It captures interactions between features while providing a robust baseline for tabular data.

**LightGBM.**  
This is a gradient boosting tree model using histogram-based and leaf-wise growth. It serves as a strong boosting baseline.

**XGBoost.**  
XGBoost is the central model of the thesis. It is selected because it is effective on tabular data, handles nonlinear feature interactions, supports regularization, and provides feature-importance diagnostics.

All models are trained on leakage-controlled feature sets. Future price columns and label-generating columns are excluded from model input.

### 5.4 Preprocessing Pipeline

For all model experiments, the preprocessing pipeline follows the same general structure:

1. Remove leakage columns from candidate features.
2. Separate numerical and categorical features.
3. Impute missing numerical values using training-set medians.
4. Impute missing categorical values using the most frequent training-set category or an explicit unknown category.
5. One-hot encode categorical variables.
6. Train the classifier on the processed feature matrix.

Preprocessing statistics are fit only on the training set, then applied to the test set. This prevents test-set information from leaking into the training process.

### 5.5 Split Strategy

The experiments use two split strategies, depending on subset size and temporal feasibility.

**Time split.**  
The time split is the primary evaluation method. Training samples are drawn from events before 2025, and test samples are drawn from 2025 onward. This setup better approximates real deployment, where a model trained on past events is evaluated on future events. It is used when the subset contains enough observations and both classes are present in train and test partitions.

**Stratified random 80/20 split.**  
For small event-specific subsets, the time split may produce too few test observations or may contain only one class in either train or test. In those cases, a stratified random 80/20 split is used to preserve class balance and allow exploratory comparison. Results from random splits are reported with caution because they mix years between train and test and therefore do not provide the same evidence of temporal generalization as time splits.

The thesis should therefore interpret time-split results as stronger evidence and random-split results as exploratory subset evidence.

### 5.6 Threshold Selection

Some experiments use a fixed 0.5 classification threshold. Other event-specific experiments report an optimized threshold selected by scanning candidate thresholds on the held-out test predictions. Threshold optimization can improve accuracy or F1 on the reported test set, but it can also be optimistic. Therefore, threshold-optimized results are useful for understanding attainable decision boundaries but should be interpreted cautiously unless confirmed on future out-of-time data.

Where possible, both fixed-threshold and optimized-threshold results are reported, especially for the XGBoost bearish-pretrend experiments.

### 5.7 Short-Term Prediction Setup: T+1 and T+3

The short-term experiments evaluate price reaction at T+1 and T+3 trading sessions after the adjusted ex-right date.

The T+1 experiment includes all-events and selected event/regime subsets:

- all_events_full
- cash_dividend
- rights_issue
- mixed_event_bearish_pretrend
- bearish_pretrend

The all-events T+1 experiment uses a time split. Smaller subsets use stratified random 80/20 splits due to limited sample sizes.

The T+3 all-events experiment uses the primary abnormal-return binary dataset with 1,682 samples and a time split. A dedicated T+3 XGBoost experiment is also run for the bearish-pretrend subset under a stratified random split to provide a direct high-signal reference.

Important short-term observations:

- All-events prediction remains moderate.
- Logistic Regression and Random Forest are competitive on pooled short-term prediction.
- Event-specific subsets, especially rights_issue and bearish_pretrend, can produce higher accuracy under random splits.
- High random-split subset results should be treated as exploratory rather than universal performance claims.

### 5.8 Medium-Term Prediction Setup: T+7 and T+10

The medium-term experiments evaluate T+7 and T+10 trading-session horizons after the adjusted ex-right date.

The T+7 binary dataset contains 2,015 samples. The T+10 binary dataset contains 2,107 samples. Both use abnormal-return labels with a neutral zone. All-events experiments use time splits, while smaller event-specific subsets may use stratified random splits when they do not satisfy the time-split conditions.

The medium-term experiments are used to assess whether corporate-action effects persist beyond the immediate post-event period. The results show that all-events medium-term prediction remains difficult, while some rights-issue and bearish-pretrend subsets show stronger exploratory performance.

### 5.9 Baseline and XGBoost Comparison

The final comparison includes Logistic Regression, Random Forest, LightGBM, and XGBoost across the evaluated horizons.

For the primary T+3 all-events setup with 1,682 samples, the recorded results are:

| Model | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 65.8% | 65.9% | 70.9% |
| Random Forest | 63.1% | 53.6% | 67.6% |
| LightGBM | 60.3% | 33.1% | 56.5% |
| XGBoost | 58.8% | 28.6% | 64.8% |

These all-event results show that XGBoost is not universally superior on the pooled dataset. This supports the thesis argument that event heterogeneity is substantial and that selective prediction is more appropriate than a universal event predictor.

For the T+1 rights_issue subset under stratified random split, the strongest observed results are:

| Model | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 70.8% | 75.9% | 70.6% |
| Random Forest | 87.5% | 88.9% | 84.6% |
| LightGBM | 91.7% | 92.3% | 97.9% |
| XGBoost | 91.7% | 92.9% | 91.6% |

This result is promising but exploratory because the test set contains only 24 observations and uses a random split.

For the T+3 bearish-pretrend XGBoost random-split reference:

| Evaluation | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| fixed threshold 0.50 | 83.3% | 82.4% | 90.6% |
| optimized threshold 0.48 | 83.3% | 82.4% | 90.6% |

For the T+1 bearish-pretrend XGBoost random-split reference:

| Evaluation | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| fixed threshold 0.50 | 82.6% | 81.8% | 91.2% |
| optimized threshold 0.54 | 89.1% | 87.8% | 91.2% |

These bearish-pretrend results indicate that predictive signal is stronger in selected market contexts, but they should not be presented as out-of-time generalization results.

### 5.10 Event-Specific and High-Signal Experiments

The experiments include subset-specific training to test whether certain event categories or regimes contain stronger predictive structure. The most important subsets are:

- rights_issue
- cash_dividend
- mixed_event_bearish_pretrend
- bearish_pretrend
- all_events_full

The high-signal-zone analysis suggests that bearish-pretrend events and rights-issue events are more promising than the pooled event population. However, the strongest high-signal results are often based on smaller samples and random splits. Therefore, they are best interpreted as candidate regimes for future validation, not final proof of deployment-level performance.

### 5.11 Leakage Prevention in Experiments

The training setup explicitly excludes future information from input features. The following variables are treated as target or analysis variables only:

- close_a_plus_1
- close_a_plus_3
- close_a_plus_5
- close_a_plus_7
- close_a_plus_10
- stock_return_1d
- stock_return_3d
- stock_return_5d
- stock_return_7d
- stock_return_10d
- abnormal_return_1d
- abnormal_return_3d
- abnormal_return_5d
- abnormal_return_7d
- abnormal_return_10d
- label_abnormal_1d
- label_abnormal_3d
- label_abnormal_5d
- label_abnormal_7d
- label_abnormal_10d

Event anchor dates are used to align windows and define horizons, but future returns are never used as predictive features.

### 5.12 Recommended Interpretation for the Thesis

The thesis should present the experimental results in a conservative way:

1. All-event prediction is noisy and only moderately accurate.
2. Abnormal-return labeling and neutral-zone filtering improve target quality.
3. Event-specific and regime-specific subsets show stronger predictive signal than pooled events.
4. High accuracies above 80% or 90% are observed mainly in small random-split subset experiments, so they should be reported with sample size, split type, and caution.
5. The strongest defensible conclusion is selective prediction: the framework is useful for identifying event regimes where prediction is more reliable, not for predicting every corporate action equally well.

### 5.13 Suggested Chapter 5 Wording

The following paragraph can be adapted into Chapter 5:

> The experiments are conducted on a final event-price dataset covering the period from 01/01/2020 to 20/05/2026. All events are anchored at the validated and trading-day-adjusted ex-right date. Binary labels are constructed from abnormal returns over T+1, T+3, T+7, and T+10 trading-session horizons, using a 1% neutral zone to exclude weakly informative price reactions from binary training. Four classifiers are evaluated: Logistic Regression, Random Forest, LightGBM, and XGBoost. Time-based splitting is used as the primary validation strategy when a subset contains sufficient observations and both classes in train and test partitions. Stratified random 80/20 splitting is used only for smaller event-specific subsets where a time split is statistically infeasible. Consequently, time-split results are interpreted as stronger evidence of temporal generalization, while random-split subset results are treated as exploratory evidence of concentrated event-specific signal.

### 5.14 Suggested Methodological Caveat

The following caveat should appear near the results discussion:

> High accuracies observed in small event-specific subsets should not be interpreted as universal event-prediction performance. These results indicate that some event-market regimes may contain stronger predictive signal, but they require additional out-of-time validation before being used as generalizable claims. The main conclusion is therefore selective: the model is most useful when it identifies and predicts high-signal event regimes while abstaining from low-signal regimes.

---

## Source Files Used

The notes above are based on the current LaTeX chapters and final experiment outputs:

- `thesis_report/chapters/chapter3_research_methodology.tex`
- `thesis_report/chapters/chapter5_experimental_setup.tex`
- `reports/four_model_horizon_comparison.md`
- `reports/baseline_model_comparison.csv`
- `reports/t1_exright_model_results.csv`
- `reports/t1_bearish_pretrend_xgboost_random_split.csv`
- `reports/t3_bearish_pretrend_xgboost_random_split.csv`
- `reports/t7_exright_model_results.csv`
- `reports/t10_exright_model_results.csv`
- `data/processed/ml_dataset_abnormal_full.csv`
- `data/processed/ml_dataset_abnormal_binary.csv`

