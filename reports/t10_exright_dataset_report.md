# T+10 Ex-Right Dataset Report

- input: `data/processed/ml_dataset_abnormal_full.csv`
- anchor: first validated ex-right trading date (`adjusted_event_date`)
- neutral_threshold: `0.01`
- full_rows: 2398
- binary_rows: 2107
- neutral_rows: 291
- label_distribution: {0: 1399, 1: 708}
- abnormal_return_T10_min: -0.280517
- abnormal_return_T10_median: -0.020002
- abnormal_return_T10_max: 0.770255

No news crawling, LLM extraction, price crawling, or event-window rebuild was performed.