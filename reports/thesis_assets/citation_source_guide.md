# Citation Source Guide

This guide lists the citation areas needed for the final thesis update. It is a search guide, not a bibliography. Verify every source manually before adding it to BibTeX.

## Source quality order

1. Peer-reviewed journal articles and conference papers.
2. Working papers from SSRN, arXiv, NBER, universities, or recognized research institutes, when peer-reviewed sources are limited.
3. Official documentation from exchanges, regulators, depositories, and data providers.
4. Technical documentation for libraries and models, such as XGBoost, LightGBM, scikit-learn, vnstock, or Ollama/Gemma runtime notes.
5. News or blog posts only for implementation context; do not use them as primary evidence for research claims.

## Core citation themes and search queries

### Event study and abnormal returns

Use these for Chapter 2 methodology and Chapter 3 labeling design.

- `event study methodology abnormal returns stock market`
- `cumulative abnormal return event study methodology`
- `market model event study abnormal return finance`
- `short window event study stock price reaction`
- `event study emerging markets abnormal returns`

What to cite: a foundational event-study method paper, one modern survey or textbook-style reference, and one applied finance paper using abnormal returns around corporate announcements.

### Corporate actions and ex-dividend/ex-right dates

Use these around the event-window construction and T+10 ex-right anchored experiment.

- `ex dividend date price reaction stock market`
- `cash dividend announcement ex dividend date abnormal return`
- `stock dividend rights issue price reaction event study`
- `rights issue announcement abnormal return emerging market`
- `corporate actions ex-right date price adjustment`

What to cite: studies on cash dividends, stock dividends, rights issues, and ex-dividend or ex-right price behavior. If Vietnamese-market papers are scarce, cite broader emerging-market evidence and state the limitation.

### Vietnamese stock market context

Use these to justify the data setting and market-specific limitations.

- `Vietnam stock market dividend event study`
- `Vietnamese stock market corporate announcements abnormal returns`
- `HOSE HNX UPCOM market microstructure Vietnam`
- `Vietnam stock market efficiency event study`
- `Vietnam corporate action dividend rights issue stock price reaction`

Also collect official references for terminology and data fields from HOSE, HNX, VSDC, SSC, and exchange/depository documentation. Use official sources for definitions such as ex-right date, record date, payment date, and corporate action processing.

### Machine learning for tabular financial prediction

Use these in Chapter 5 model setup and Chapter 6 discussion.

- `XGBoost tabular data classification financial prediction`
- `LightGBM gradient boosting decision trees tabular data`
- `random forest logistic regression baseline financial prediction`
- `machine learning stock return prediction tabular features`
- `gradient boosting stock return prediction event features`

What to cite: the original XGBoost paper, the LightGBM paper, and one or two applied financial prediction papers using tree-based tabular models. The baseline section should cite why Logistic Regression and Random Forest are standard comparators.

### Time split and leakage prevention

Use these where the thesis explains train/test design.

- `time series cross validation financial machine learning leakage`
- `look-ahead bias financial machine learning train test split`
- `purged cross validation financial machine learning`
- `walk forward validation stock prediction`

What to cite: sources on look-ahead bias and time-aware validation. Explain that future close/return/label columns are excluded from feature inputs.

### LLM-assisted information extraction

Use these in the extraction methodology, not in the prediction section.

- `large language models information extraction financial news structured events`
- `LLM assisted information extraction financial text`
- `financial event extraction from news text`
- `rule based and LLM information extraction hybrid pipeline`

What to cite: financial event extraction or information extraction papers. Make clear that the LLM is not a price predictor in this thesis; it only helps convert unstructured text to structured event fields.

## Suggested placement in LaTeX

- Chapter 2: event study, abnormal returns, corporate actions, Vietnamese market context, ML baselines.
- Chapter 3: event extraction schema, LLM-assisted extraction, leakage-safe dataset construction.
- Chapter 5: baseline model setup, XGBoost/LightGBM details, time split, evaluation metrics.
- Chapter 6: selective prediction interpretation, T+10 ex-right experiment, limitations of all-event prediction.
- Chapter 7: limitations and future work such as sector-aware modeling and out-of-time validation.

## Citation cautions

- Do not cite CafeF news articles as academic evidence; use them only as data source examples if needed.
- Do not cite vnstock/CafeF fallback as proof of market behavior; cite them only for data collection/tooling if documented.
- Do not use sources from the archived/mock/synthetic phase to support final claims.
- Do not overclaim 75 percent accuracy. Cite selective prediction and report coverage with any high-accuracy subset.