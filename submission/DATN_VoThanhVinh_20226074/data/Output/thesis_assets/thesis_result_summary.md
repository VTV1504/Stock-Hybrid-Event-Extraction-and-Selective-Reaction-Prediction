# Thesis Result Summary

## Dataset Statistics

- event_windows rows: 2470
- abnormal_full rows: 2470
- abnormal_binary rows: 1682
- price rows: 237683
- tickers: 219

## Main Model Results

| group | coverage | samples | accuracy | precision | recall | F1 | ROC-AUC | stability_note | interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_events_full | 1.0 | 1682 | 0.5624123422159888 | 0.483271375464684 | 0.8843537414965986 | 0.625 | 0.5984162161284562 | model-level benchmark; see walk-forward and validation reports | Baseline pooled prediction; noisy due to event heterogeneity. |
| mixed_event | 0.7645968489341983 | 825 | 0.6715328467153284 | 0.5846153846153846 | 0.6785714285714286 | 0.628099173553719 | 0.6865906084656085 | model-level benchmark; see walk-forward and validation reports | Best event-type-level model, useful but weaker than bearish_pretrend. |
| bearish_pretrend | 0.2155555555555555 | 194 | 0.7948717948717948 | 0.75 | 0.75 | 0.75 | 0.8722826086956522 | candidate; yearly folds often sample-limited | Strongest candidate high-signal zone; do not overclaim because yearly folds are thin. |
| bullish_pretrend | 0.3555555555555555 | 320 | 0.69 | 0.4583333333333333 | 0.3793103448275862 | 0.4150943396226415 | 0.6600291403593977 | candidate; yearly folds often sample-limited | Candidate subset; requires more out-of-time validation. |
| dividend_yield_top25 | 0.2222222222222222 | 200 | 0.6060606060606061 | 0.4523809523809524 | 0.5428571428571428 | 0.4935064935064935 | 0.6535714285714285 | candidate; yearly folds often sample-limited | Candidate subset; requires more out-of-time validation. |
| market_regime=bullish | 0.5011111111111111 | 451 | 0.6298342541436464 | 0.6644295302013423 | 0.853448275862069 | 0.7471698113207547 | 0.5100132625994694 | candidate; yearly folds often sample-limited | Candidate subset; requires more out-of-time validation. |

## Event-Specific Findings

| event_model | status | sample_count | coverage | accuracy | precision | recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cash_dividend | trained | 107 | 0.0991658943466172 | 0.8636363636363636 | 0.6666666666666666 | 0.8 | 0.7272727272727273 | 0.8352941176470589 |
| cash_dividend_bearish_pretrend | skipped_insufficient_samples | 20 | 0.0185356811862835 | nan | nan | nan | nan | nan |
| stock_dividend | skipped_insufficient_samples | 31 | 0.0287303058387395 | nan | nan | nan | nan | nan |
| stock_dividend_bearish_pretrend | skipped_insufficient_samples | 5 | 0.0046339202965708 | nan | nan | nan | nan | nan |
| rights_issue | trained | 116 | 0.1075069508804448 | 0.9166666666666666 | 0.8666666666666667 | 1.0 | 0.9285714285714286 | 0.916083916083916 |
| rights_issue_bearish_pretrend | skipped_insufficient_samples | 26 | 0.0240963855421686 | nan | nan | nan | nan | nan |
| mixed_event | trained | 825 | 0.7645968489341983 | 0.5328467153284672 | 0.4652173913043478 | 0.9553571428571428 | 0.6257309941520468 | 0.6430224867724867 |
| mixed_event_bearish_pretrend | trained | 177 | 0.1640407784986098 | 0.8611111111111112 | 0.8333333333333334 | 0.8823529411764706 | 0.8571428571428571 | 0.9256965944272446 |

## Reaction Analysis Findings

| event_type | horizon | sample_count | avg_stock_return | median_stock_return | avg_abnormal_return | median_abnormal_return | win_rate | loss_rate | neutral_rate | volatility_after_event | avg_volume_change | CAR[-3,+3] | CAR[-5,+5] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cash_dividend | 3d | 210 | -0.0086023736190571 | -0.0050481463240662 | -0.0104667174172296 | -0.0088683117155921 | 0.3476190476190476 | 0.6523809523809524 | 0.3619047619047619 | 0.0381662000479152 | 13.691248245758471 | -0.0061753297123487 | 0.0053259713757199 |
| mixed_dividend | 3d | 1987 | -0.0014140633318123 | 0.0 | -0.0041875026023252 | -0.0046426416968659 | 0.4021137393054856 | 0.5978862606945143 | 0.3155510820332159 | 0.0482856477986247 | 0.7853870420701068 | 0.0025401979439234 | 0.0078928039065826 |
| rights_issue | 3d | 206 | 0.0067503727309521 | 0.0030769230769231 | 0.0039064092492756 | -0.0010862384141561 | 0.4805825242718446 | 0.5194174757281553 | 0.3300970873786408 | 0.0542849160487911 | 0.0847907429495215 | 0.0310906698204884 | 0.0416169977490393 |
| stock_dividend | 3d | 67 | -0.0055726888613855 | -0.0041152263374486 | -0.0092793262033854 | -0.0079616774104587 | 0.373134328358209 | 0.6268656716417911 | 0.2537313432835821 | 0.0287602038525259 | 0.4709954002058055 | 0.0011234095516043 | 0.0069807700623195 |

## Limitations

- Selective subsets have smaller sample sizes than all-event prediction.
- Some event-specific groups are marked insufficient sample.
- Market benchmark uses available price universe when VNINDEX is absent.
- Extraction uncertainty remains part of the pipeline risk.