# Final Evaluation Summary

| group | coverage | samples | accuracy | precision | recall | F1 | ROC-AUC | stability_note | interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bearish_pretrend | 0.2155555555555555 | 194 | 0.7948717948717948 | 0.75 | 0.75 | 0.75 | 0.8722826086956522 | candidate; yearly folds often sample-limited | Strongest candidate high-signal zone; do not overclaim because yearly folds are thin. |
| bullish_pretrend | 0.3555555555555555 | 320 | 0.69 | 0.4583333333333333 | 0.3793103448275862 | 0.4150943396226415 | 0.6600291403593977 | candidate; yearly folds often sample-limited | Candidate subset; requires more out-of-time validation. |
| mixed_event | 0.7645968489341983 | 825 | 0.6715328467153284 | 0.5846153846153846 | 0.6785714285714286 | 0.628099173553719 | 0.6865906084656085 | model-level benchmark; see walk-forward and validation reports | Best event-type-level model, useful but weaker than bearish_pretrend. |
| market_regime=bullish | 0.5011111111111111 | 451 | 0.6298342541436464 | 0.6644295302013423 | 0.853448275862069 | 0.7471698113207547 | 0.5100132625994694 | candidate; yearly folds often sample-limited | Candidate subset; requires more out-of-time validation. |
| dividend_yield_top25 | 0.2222222222222222 | 200 | 0.6060606060606061 | 0.4523809523809524 | 0.5428571428571428 | 0.4935064935064935 | 0.6535714285714285 | candidate; yearly folds often sample-limited | Candidate subset; requires more out-of-time validation. |
| all_events_full | 1.0 | 1682 | 0.5624123422159888 | 0.483271375464684 | 0.8843537414965986 | 0.625 | 0.5984162161284562 | model-level benchmark; see walk-forward and validation reports | Baseline pooled prediction; noisy due to event heterogeneity. |

The final result should be presented as selective prediction. The system is not a universal stock direction predictor.