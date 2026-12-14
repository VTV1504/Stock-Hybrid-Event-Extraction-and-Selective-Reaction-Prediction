# Final Research Findings

1. Prediction on the full event universe remains noisy because event mechanisms and market regimes are heterogeneous.
2. Event types should not be mixed blindly; mixed_event is stronger than other event-type buckets mostly because it has more stable sample coverage.
3. Abnormal-return labels and a neutral zone reduce noise by removing broad-market moves and tiny non-tradable reactions.
4. Domain-zone filtering is more effective than confidence filtering because model probability is not a reliable uncertainty proxy here.
5. `bearish_pretrend` is the strongest current high-signal candidate.
6. The final system output is a selective prediction signal, not a universal stock direction predictor.
7. Reaction analysis explains how returns differ by event_type, market_context, and signal_zone.

## Limitations

- The strongest subset has limited sample size.
- Yearly validation often has insufficient samples.
- Data covers only 2020 to current collected data.
- Extraction uncertainty remains.
- Sector-aware modeling is not implemented yet.

## Future Work

- Expand data sources and event coverage.
- Add sector and liquidity regimes.
- Add intraday reaction studies.
- Add stronger out-of-time validation as new data arrives.