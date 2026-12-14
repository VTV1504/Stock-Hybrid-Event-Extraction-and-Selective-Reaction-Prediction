# Final High-Signal Candidates

| subset_name | coverage | accuracy | f1 | roc_auc | threshold | sample_count | reliability_note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bearish_pretrend | 0.21555555555555556 | 0.7948717948717948 | 0.75 | 0.8722826086956522 | 0.6 | 194 | unstable |
| bullish_pretrend | 0.35555555555555557 | 0.69 | 0.41509433962264153 | 0.6600291403593977 | 0.34 | 320 | unstable |
| mixed_bullish_pretrend | 0.2644444444444444 | 0.6774193548387096 | 0.2857142857142857 | 0.7955865272938443 | 0.28 | 238 | unstable |
| market_regime=bullish | 0.5011111111111111 | 0.6298342541436464 | 0.7471698113207547 | 0.5100132625994694 | 0.24 | 451 | unstable |
| dividend_yield_top25 | 0.2222222222222222 | 0.6060606060606061 | 0.4935064935064935 | 0.6535714285714285 | 0.3 | 200 | unstable |

## Reading Guide

- `strong_candidate`: passes accuracy/coverage thresholds and has at least two evaluable yearly folds.
- `needs_more_validation`: promising but has thin yearly evidence.
- `unstable`: do not present as robust signal yet.