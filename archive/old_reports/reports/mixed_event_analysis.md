# Mixed Event Signal Analysis

- mixed_event sample_count: 1987
- other event sample_count: 483

## Key Comparisons

- mixed_event has higher median event size: 0.120000 vs 0.000000
- mixed_event has lower median 10d pre-event volatility: 0.024467 vs 0.029045
- mixed_event has lower median abnormal volume: -0.477750 vs -0.294628
- mixed_event has lower median volume spike: 0.825243 vs 0.890089
- mixed_event has lower median 1d abnormal reaction: -0.003003 vs -0.002187
- mixed_event has higher median 3d abnormal reaction: -0.004643 vs -0.007235

## Interpretation

- mixed_event currently has the largest usable sample size, so its signal is more stable than smaller event buckets.
- Compare `mixed_event_feature_stats.csv` before treating the result as causal; the model may also benefit from cleaner labels and repeated ticker patterns.