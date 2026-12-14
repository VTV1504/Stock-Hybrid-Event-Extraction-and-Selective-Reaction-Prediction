# Revision Technical Audit

## Scope and Safety

This audit reads existing artifacts only. It does not crawl, extract, rebuild prices, retrain models, or overwrite legacy results.

## Repository Structure

| area | files | size_mb |
| --- | --- | --- |
| src | 39 | 0.2 |
| scripts | 54 | 0.531 |
| configs | 3 | 0.004 |
| data/raw | 4 | 37.426 |
| data/processed | 12 | 68.808 |
| models | 131 | 38.719 |
| reports | 464 | 20.069 |

## Dataset Inventory

| dataset | path | rows | columns | date_min | date_max | sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| articles | data/raw/cafef_articles.jsonl | 1596 | JSONL | not scanned | not scanned | 85915f8a83789b30cb7af86a962a099d9b4ba9905db787f5d516a1c5bd6da68a |
| article_links | data/raw/cafef_article_links.csv | 1596 | 4 | 2021-04-28 | 2026-05-20 | 7d12dbc09397609efec962d6e3b198aa24a5f95327e12d344fd197320d9ada1d |
| validated_events | data/processed/extracted_events_validated.csv | 7035 | 23 | 2016-05-12 | 2026-06-10 | 0a800368a7516ef554e845a60e654db4e76b0370fd07e4d6a6ecf8f9f8775af9 |
| recovered_events | data/processed/extracted_events_validated_recovered.csv | 7035 | 27 | 2016-05-12 | 2026-06-10 | 348b37b296f4a6782a79677c983490df8b91b36c281ab565a07955caf07b4896 |
| event_windows | data/processed/event_windows.csv | 2470 | 48 | 2020-12-30 | 2026-05-15 | e7d3b7cce1bc580faa49d88005d53932dc37e1879283e54cc961876edc48155e |
| abnormal_full | data/processed/ml_dataset_abnormal_full.csv | 2470 | 114 | 2020-12-30 | 2026-05-15 | 16e563782bd5352b8469ec8c7bd2667b1a64243a61cefe5bbd561f0ec0ccca86 |
| abnormal_binary | data/processed/ml_dataset_abnormal_binary.csv | 1682 | 114 | 2020-12-30 | 2026-05-15 | e1894d222d82229e50ed1c150df3899dcf70ed3b71bffddf57148f97856f0dc3 |
| t7_full | data/processed/ml_dataset_T7_exright_full.csv | 2430 | 123 | 2020-12-30 | 2026-05-11 | a43995fc14c9faa792fbdc54a426e10eee8b1575b3436b622eea2064921cd7ab |
| t7_binary | data/processed/ml_dataset_T7_exright_binary.csv | 2015 | 123 | 2020-12-30 | 2026-05-11 | 24846c518d203840d67e78959b165e47ac90f422da9cf8fa4c49991e21db2946 |
| real_prices | data/raw/price_data_real.csv | 237683 | 9 | 2020-01-02 | 2026-05-20 | 6cfcbcdd2b8aca02e8ff87e2b864b1bd5d97a34287f00c903f274d6da88867b9 |

## Current Pipeline

CafeF listing/articles -> hybrid rule-first event extraction with optional Gemma fallback -> validation/date recovery -> real vnstock/CafeF prices -> ex-right-date event windows -> advanced/event-specific features -> market-adjusted abnormal-return labels -> tabular models -> selective/reaction reports.

## Current Dataset and Accounting

| stage | count | definition |
| --- | --- | --- |
| Crawled articles | 1596 | non-empty JSONL records |
| Listing/candidate links | 1596 | rows in CafeF article-link export |
| Validated event rows | 7035 | all validation statuses |
| Recovered event rows | 7035 | conservative recovery output |
| Usable-status recovered events | 7013 | validation_status != invalid |
| Events with parseable ex-right date | 3154 | recovered-event source |
| Event-window rows | 2470 | valid ticker/date/price anchor and required horizon |
| Abnormal full rows | 2470 | includes neutral/missing targets |
| Abnormal T+3 binary rows | 1682 | legacy binary export filtered on T+3 |
| T+7 complete-window rows | 2430 | seven-session return and benchmark available |
| T+7 binary rows | 2015 | T+7 abnormal return outside the +/-1% neutral zone |

The principal research artifact is `data/processed/ml_dataset_abnormal_full.csv`. The existing `ml_dataset_abnormal_binary.csv` is specifically filtered using the legacy T+3 binary target; revision experiments must filter each horizon independently from the full dataset.

## Features

The abnormal full dataset contains 114 columns. A prefix-based audit identifies 77 candidate non-future columns before the stricter revision feature policy is applied.

Feature families include event attributes, pre-event returns, pre-event volatility, volume context, event intensity, market pretrend, timing, and backward-looking event-history comparisons. Future prices, future returns, benchmark outcome returns, and labels must remain target/evaluation metadata only.

## Labels

Existing labels are `label_abnormal_{1,3,5,10}d`, derived from stock forward returns minus VNINDEX or an equal-weighted market proxy, with a legacy +/-1% neutral zone. The revision protocol preserves this definition unless a sensitivity experiment explicitly changes the neutral threshold.

## Current Split, Training, and Selection

Legacy scripts generally use a 2025 boundary and fall back to stratified random 80/20 splits when temporal samples are insufficient. XGBoost hyperparameters are selected by three-fold CV on the legacy training partition. However, the legacy threshold optimizer consumes the same evaluation labels later reported as test metrics, and several subgroup/score experiments inspect evaluation performance. These outputs are exploratory and cannot serve as untouched final-test evidence.

## Current Models and Representative Legacy Metrics

Models present include Logistic Regression, Random Forest, LightGBM, and XGBoost. The requested revision baselines additionally require majority-class and event-prior predictors.

| experiment | horizon | split_method | threshold | train_rows | test_rows | accuracy | balanced_accuracy | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_events_full | 1 | time_split_adjusted_event_date | 0.26 | 658 | 421 | 0.517814726840855 | 0.5824650365842363 | 0.6329113924050633 | 0.6342618319903678 |
| all_events_full | 3 | time_split_adjusted_event_date | 0.36 | 969 | 713 | 0.5624123422159888 | 0.6104346273115451 | 0.625 | 0.5984162161284562 |
| all_events_full | 5 | time_split_adjusted_event_date | 0.1 | 1107 | 761 | 0.3337713534822601 | 0.5 | 0.5004926108374385 | 0.5367182282688037 |
| all_events_full | 10 | time_split_adjusted_event_date | 0.5 | 1190 | 917 | 0.5539803707742639 | 0.6006357781863374 | 0.5578378378378378 | 0.5963090970717227 |

## Reusable Components

- Real-price validation and mock-data refusal logic.
- Per-ticker trading-session event-window construction.
- Per-row event and pre-event feature calculations.
- Prefix-based future-feature exclusion as a first defensive layer.
- Scikit-learn pipelines that fit imputers/encoders with model fitting.
- Existing event extraction, validation, and Gemma JSON-validation chain.

## Components Requiring Revision

- Centralized train/calibration/final-test dates with purge and embargo.
- Calibration-only hyperparameter, probability-calibration, classification-threshold, subgroup, and selection-threshold decisions.
- Removal or fold-local recomputation of dataset-wide quantile/min-max features.
- Formal selective-risk, coverage, abstention, risk-coverage, and AURC evaluation.
- Cluster/time-aware confidence intervals and reproducible manifests.

## Unresolved or Data-Limited Points

- Article records generally provide publication dates but not reliable intraday timestamps, so pre-close versus post-close availability cannot be established per article.
- The available market benchmark is an equal-weighted price-universe proxy when VNINDEX is absent.
- No manually annotated extraction gold set was found; extraction precision/recall/F1 cannot be claimed.
- The price files expose a single close convention; raw-versus-adjusted corporate-action return robustness cannot be reconstructed without a second verified price field/source.