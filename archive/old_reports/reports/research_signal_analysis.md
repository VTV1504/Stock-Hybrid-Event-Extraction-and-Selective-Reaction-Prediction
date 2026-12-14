# Research Signal Analysis

## Executive Summary

- Predictive signal is concentrated in specific pre-event trend and payout zones.
- Raw confidence/event-signal ranking alone is weaker than explicit subset discovery.
- Best discovered zone exceeds 75% accuracy, but at lower coverage than all-event prediction.
- The current pathway toward >75% selective accuracy is regime/subset filtering first, then XGBoost direction prediction.

## Best High-Signal Zones

| subset_name | sample_count | coverage_ratio | accuracy | balanced_accuracy | f1 | roc_auc | threshold | class_balance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bearish_pretrend | 228 | 0.211306765523633 | 0.9130434782608696 | 0.9115384615384616 | 0.9 | 0.9230769230769232 | 0.6 | pos=98, neg=130 |
| bullish_pretrend | 395 | 0.366079703429101 | 0.7952755905511811 | 0.8162329982259018 | 0.717391304347826 | 0.7817859254878771 | 0.34 | pos=138, neg=257 |
| dividend_yield_top25 | 240 | 0.2224281742354031 | 0.7606837606837606 | 0.7764762516046213 | 0.7083333333333334 | 0.7679717586649552 | 0.3 | pos=71, neg=169 |
| mixed_bullish_pretrend | 299 | 0.2771084337349397 | 0.7560975609756098 | 0.7427609427609427 | 0.6551724137931034 | 0.7676767676767677 | 0.28 | pos=106, neg=193 |
| market_regime=bullish | 521 | 0.4828544949026876 | 0.7225130890052356 | 0.6443751443751444 | 0.8140350877192982 | 0.6596789096789097 | 0.24 | pos=247, neg=274 |
| abnormal_volume_zscore_top25 | 226 | 0.2094531974050046 | 0.7192982456140351 | 0.7092592592592593 | 0.7714285714285715 | 0.6160493827160494 | 0.28 | pos=109, neg=117 |
| volume_spike_ratio_top50 | 466 | 0.4318813716404078 | 0.718562874251497 | 0.6695780006918022 | 0.5346534653465347 | 0.5755793842960912 | 0.5 | pos=167, neg=299 |
| volume_spike_ratio_top25 | 243 | 0.2252085264133456 | 0.7125 | 0.7036363636363636 | 0.5964912280701754 | 0.7018181818181819 | 0.34 | pos=93, neg=150 |
| event_signal_score_top25 | 363 | 0.3364226135310472 | 0.6535433070866141 | 0.680952380952381 | 0.5925925925925926 | 0.6260504201680672 | 0.18 | pos=117, neg=246 |
| dividend_yield_top50 | 473 | 0.438368860055607 | 0.6417112299465241 | 0.6545682850992586 | 0.6127167630057804 | 0.6749581439846927 | 0.3 | pos=177, neg=296 |

## Zones Above 70% Accuracy

| subset_name | sample_count | coverage_ratio | accuracy | balanced_accuracy | f1 | roc_auc | threshold | class_balance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bearish_pretrend | 228 | 0.211306765523633 | 0.9130434782608696 | 0.9115384615384616 | 0.9 | 0.9230769230769232 | 0.6 | pos=98, neg=130 |
| bullish_pretrend | 395 | 0.366079703429101 | 0.7952755905511811 | 0.8162329982259018 | 0.717391304347826 | 0.7817859254878771 | 0.34 | pos=138, neg=257 |
| dividend_yield_top25 | 240 | 0.2224281742354031 | 0.7606837606837606 | 0.7764762516046213 | 0.7083333333333334 | 0.7679717586649552 | 0.3 | pos=71, neg=169 |
| mixed_bullish_pretrend | 299 | 0.2771084337349397 | 0.7560975609756098 | 0.7427609427609427 | 0.6551724137931034 | 0.7676767676767677 | 0.28 | pos=106, neg=193 |
| market_regime=bullish | 521 | 0.4828544949026876 | 0.7225130890052356 | 0.6443751443751444 | 0.8140350877192982 | 0.6596789096789097 | 0.24 | pos=247, neg=274 |
| abnormal_volume_zscore_top25 | 226 | 0.2094531974050046 | 0.7192982456140351 | 0.7092592592592593 | 0.7714285714285715 | 0.6160493827160494 | 0.28 | pos=109, neg=117 |
| volume_spike_ratio_top50 | 466 | 0.4318813716404078 | 0.718562874251497 | 0.6695780006918022 | 0.5346534653465347 | 0.5755793842960912 | 0.5 | pos=167, neg=299 |
| volume_spike_ratio_top25 | 243 | 0.2252085264133456 | 0.7125 | 0.7036363636363636 | 0.5964912280701754 | 0.7018181818181819 | 0.34 | pos=93, neg=150 |

## Selective Prediction Coverage Trade-Off

| subset_strategy | coverage | sample_count | threshold | accuracy | f1 | roc_auc | positive_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid_margin_signal | 0.25 | 105 | 0.26 | 0.6476190476190476 | 0.5747126436781609 | 0.6718898385565052 | 0.2571428571428571 |
| probability_margin | 0.25 | 105 | 0.26 | 0.638095238095238 | 0.5581395348837209 | 0.6742940603700097 | 0.2476190476190476 |
| low_entropy | 0.25 | 105 | 0.26 | 0.638095238095238 | 0.5581395348837209 | 0.6742940603700097 | 0.2476190476190476 |
| event_signal_score | 0.25 | 105 | 0.26 | 0.6190476190476191 | 0.5833333333333334 | 0.6977777777777777 | 0.2857142857142857 |
| calibrated_probability_margin | 0.25 | 105 | 0.26 | 0.6 | 0.5116279069767442 | 0.6568930041152263 | 0.2285714285714285 |
| calibrated_low_entropy | 0.25 | 105 | 0.26 | 0.6 | 0.5116279069767442 | 0.6568930041152263 | 0.2285714285714285 |
| probability_margin | 0.5 | 210 | 0.26 | 0.5761904761904761 | 0.636734693877551 | 0.6740865384615384 | 0.3809523809523809 |
| low_entropy | 0.5 | 210 | 0.26 | 0.5761904761904761 | 0.636734693877551 | 0.6740865384615384 | 0.3809523809523809 |
| hybrid_margin_signal | 0.5 | 210 | 0.26 | 0.5428571428571428 | 0.5966386554621849 | 0.6341865813418658 | 0.3476190476190476 |
| calibrated_probability_margin | 0.5 | 210 | 0.26 | 0.5285714285714286 | 0.5787234042553191 | 0.6471428571428571 | 0.3333333333333333 |

## Market Regime Results

| subset_name | sample_count | coverage_ratio | accuracy | balanced_accuracy | f1 | roc_auc | threshold | class_balance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| market_regime=bullish | 521 | 0.4828544949026876 | 0.7225130890052356 | 0.6443751443751444 | 0.8140350877192982 | 0.6596789096789097 | 0.24 | pos=247, neg=274 |
| volatility_regime=high_volatility | 301 | 0.2789620018535681 | 0.3928571428571428 | 0.5054777845404748 | 0.5321100917431193 | 0.5216068167985393 | 0.1 | pos=112, neg=189 |
| market_regime=sideways | 380 | 0.3521779425393883 | 0.3010204081632653 | 0.5229580573951434 | 0.3800904977375565 | 0.4860927152317881 | 0.1 | pos=108, neg=272 |

## Best Model Rows From Abnormal XGBoost

| experiment | horizon | split_method | threshold | train_rows | test_rows | accuracy | balanced_accuracy | precision | recall | f1 | roc_auc | calibrated_accuracy | calibrated_f1 | calibrated_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| event_type_mixed_event | 1 | time_split_adjusted_event_date | 0.48 | 551 | 274 | 0.6715328467153284 | 0.6726190476190477 | 0.5846153846153846 | 0.6785714285714286 | 0.628099173553719 | 0.6865906084656085 | 0.5693430656934306 | 0.0166666666666666 | 0.5903880070546736 |
| all_events_top_50pct_signal | 10 | time_split_adjusted_event_date | 0.46 | 756 | 306 | 0.6601307189542484 | 0.6361111111111111 | 0.4406779661016949 | 0.5777777777777777 | 0.5 | 0.6385802469135803 | 0.738562091503268 | 0.365079365079365 | 0.608641975308642 |
| all_events_top_25pct_signal | 1 | time_split_adjusted_event_date | 0.24 | 236 | 127 | 0.6377952755905512 | 0.6511204481792717 | 0.4677419354838709 | 0.6904761904761905 | 0.5576923076923077 | 0.6145658263305322 | 0.3543307086614173 | 0.4810126582278481 | 0.638095238095238 |
| event_type_mixed_event | 10 | time_split_adjusted_event_date | 0.52 | 1010 | 685 | 0.5795620437956205 | 0.6194851928690767 | 0.4562647754137116 | 0.7689243027888446 | 0.5727002967359051 | 0.622330952686948 | 0.6248175182481752 | 0.0153256704980842 | 0.5838627058585932 |
| event_type_mixed_event | 3 | time_split_adjusted_event_date | 0.38 | 836 | 524 | 0.5687022900763359 | 0.608835704071649 | 0.4850948509485094 | 0.8325581395348837 | 0.613013698630137 | 0.6094980055693535 | 0.566793893129771 | 0.4134366925064599 | 0.6248137277037706 |

## Mixed Event Notes

| group | sample_count | label_abnormal_1d_positive | label_abnormal_1d_negative | label_abnormal_1d_neutral | label_abnormal_3d_positive | label_abnormal_3d_negative | label_abnormal_3d_neutral | label_abnormal_10d_positive | label_abnormal_10d_negative | label_abnormal_10d_neutral | abnormal_return_1d_mean | abnormal_return_1d_median | abnormal_return_1d_std | abnormal_return_1d_p75 | abnormal_return_3d_mean | abnormal_return_3d_median | abnormal_return_3d_std | abnormal_return_3d_p75 | rolling_volatility_10d_mean | rolling_volatility_10d_median | rolling_volatility_10d_std | rolling_volatility_10d_p75 | rolling_volatility_20d_mean | rolling_volatility_20d_median | rolling_volatility_20d_std | rolling_volatility_20d_p75 | dividend_yield_mean | dividend_yield_median | dividend_yield_std | dividend_yield_p75 | volume_spike_ratio_mean | volume_spike_ratio_median | volume_spike_ratio_std | volume_spike_ratio_p75 | abnormal_volume_zscore_mean | abnormal_volume_zscore_median | abnormal_volume_zscore_std | abnormal_volume_zscore_p75 | event_size_score_mean | event_size_score_median | event_size_score_std | event_size_score_p75 | event_signal_score_mean | event_signal_score_median | event_signal_score_std | event_signal_score_p75 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mixed_event | 1987 | 341 | 484 | 1162 | 503 | 857 | 627 | 555 | 1140 | 232 | -0.001245043566275 | -0.0030025332474872 | 0.0284623951134733 | 0.004145656028802 | -0.0041875026023252 | -0.0046426416968659 | 0.0482856477986247 | 0.0102484951630422 | 0.0320765781010647 | 0.0244670633341404 | 0.031788071794803 | 0.0404799828941606 | 0.0320765781010647 | 0.0244670633341404 | 0.031788071794803 | 0.0404799828941606 | 10.205841911241135 | 0.12 | 345.4372876983849 | 0.21 | 1.7853870420701068 | 0.8252428412499337 | 19.46926428399401 | 1.2572231483925278 | 3.496546419677937 | -0.4777499648674662 | 77.74008016638315 | 0.8675417453827425 | 9.943890256750295 | 0.12 | 340.97688983877873 | 0.2 | 0.1183865421723852 | 0.1089846421580683 | 0.0855945600220938 | 0.151495671141575 |
| other_event_types | 483 | 102 | 152 | 229 | 112 | 210 | 161 | 153 | 259 | 59 | -0.0017375955506584 | -0.0021868824548096 | 0.0300154297871045 | 0.0052278211057987 | -0.0041718534324932 | -0.0072349241188081 | 0.045243704878788 | 0.0080889572798828 | 0.0408562053537992 | 0.0290451471693248 | 0.0427109583717527 | 0.0529201621554911 | 0.0408562053537992 | 0.0290451471693248 | 0.0427109583717527 | 0.0529201621554911 | 0.3143527638190954 | 0.16 | 0.3590823388030975 | 0.4 | 7.41953983758413 | 0.890088748616239 | 65.65444294705146 | 1.3979374537264644 | 5.444995145102162 | -0.2946278254943948 | 47.61846178835005 | 1.5313140484294658 | 0.1477897722567288 | 0.0 | 0.2809934931139059 | 0.15 | 0.1133370932773845 | 0.0989844691905585 | 0.1006670724750023 | 0.1442903002105728 |

## Why All-Event Prediction Is Weak

- All-event modeling pools heterogeneous mechanisms: cash dividend, stock dividend, mixed payouts, and rights issues.
- Small event moves are noisy, and even abnormal-return labels have many neutral observations.
- Event extraction/date recovery uncertainty creates residual label noise.
- Vietnamese market short-horizon moves are heavily affected by liquidity, limit moves, and broad risk sentiment.

## Why Abnormal-Return Labeling Helps

- It subtracts market-wide movement and focuses on event-specific outperformance.
- The neutral zone removes small moves that are unlikely to be tradable after costs.
- It reduces the earlier one-class/near-monotonic label failure mode.

## Why Mixed Event Is Stronger

- It has the largest usable sample size and more stable train/test splits.
- It has larger median event_size_score than other event buckets.
- Its 1d ROC-AUC remains the strongest event-type-specific result in the current run.

## Why Confidence Filtering Did Not Help Enough

- Extraction confidence is nearly non-discriminative in this dataset.
- Model probability margin improves coverage-aware accuracy modestly, but does not isolate the strongest zones.
- Domain filters such as pretrend and dividend-yield quantiles are more informative than raw confidence.

## Predictive Subsets

- `bearish_pretrend` is the strongest discovered zone: high accuracy and ROC-AUC with about 21% coverage.
- `bullish_pretrend`, `dividend_yield_top25`, and `mixed_bullish_pretrend` also exceed 75% accuracy.
- `market_regime=bullish` exceeds 72% accuracy with broader coverage.

## Coverage vs Accuracy Trade-Off

- Model-margin selective prediction reaches about 64.8% at 25% coverage.
- Explicit high-signal zone filters outperform probability-only selection.
- The practical approach is not 'predict every event', but restrict predictions to regimes with validated historical signal.

## Financial Meaning

- Selective event prediction is more realistic than universal event prediction.
- Event heterogeneity matters: payout structure, pretrend, and regime change the reaction profile.
- Strong pre-event trend zones may reflect positioning, liquidity, and investor attention before ex-right dates.

## Limitations

- Subset performance can be unstable when sample sizes are small.
- Current benchmark is an equal-weighted market proxy because VNINDEX is unavailable in price_data.
- Event taxonomy still has extraction uncertainty and mixed_event may contain multiple true mechanisms.
- No sector-aware or liquidity-bucket model has been added yet.

## Future Work

- Add sector-specific and liquidity-specific models.
- Add sentiment and article language features.
- Add graph/company relation features.
- Study intraday reaction around event dates.
- Validate high-signal zones with a stricter out-of-time holdout as the dataset grows.