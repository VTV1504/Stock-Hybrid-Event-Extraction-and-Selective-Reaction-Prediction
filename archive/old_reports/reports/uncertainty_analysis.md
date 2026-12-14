# Uncertainty Analysis

- horizon: 1d
- threshold: 0.26
- split_method: time_split_adjusted_event_date

## Calibration Metrics

| model | split_method | accuracy | f1 | roc_auc | brier_score | ece | mean_margin_correct | mean_margin_wrong |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uncalibrated | time_split_adjusted_event_date | 0.517814726840855 | 0.6329113924050633 | 0.6342618319903678 | 0.23408544063568115 | 0.05676318521029592 | 0.13216164708137512 | 0.09288085252046585 |
| calibrated | time_split_adjusted_event_date | 0.42042755344418054 | 0.5919732441471572 | 0.6364499397980921 | 0.24136250311314625 | 0.06911519918067849 | 0.09116820710034888 | 0.09656448252667983 |

## Best Selective Prediction Rows

| subset_strategy | coverage | sample_count | threshold | accuracy | f1 | roc_auc | positive_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid_margin_signal | 0.25 | 105 | 0.26 | 0.6476190476190476 | 0.5747126436781609 | 0.6718898385565052 | 0.2571428571428571 |
| probability_margin | 0.25 | 105 | 0.26 | 0.638095238095238 | 0.5581395348837209 | 0.6742940603700097 | 0.24761904761904763 |
| low_entropy | 0.25 | 105 | 0.26 | 0.638095238095238 | 0.5581395348837209 | 0.6742940603700097 | 0.24761904761904763 |
| event_signal_score | 0.25 | 105 | 0.26 | 0.6190476190476191 | 0.5833333333333334 | 0.6977777777777777 | 0.2857142857142857 |
| calibrated_probability_margin | 0.25 | 105 | 0.26 | 0.6 | 0.5116279069767442 | 0.6568930041152263 | 0.22857142857142856 |
| calibrated_low_entropy | 0.25 | 105 | 0.26 | 0.6 | 0.5116279069767442 | 0.6568930041152263 | 0.22857142857142856 |
| probability_margin | 0.5 | 210 | 0.26 | 0.5761904761904761 | 0.636734693877551 | 0.6740865384615384 | 0.38095238095238093 |
| low_entropy | 0.5 | 210 | 0.26 | 0.5761904761904761 | 0.636734693877551 | 0.6740865384615384 | 0.38095238095238093 |

## Interpretation

- If calibrated accuracy is lower but Brier/ECE improves, calibration is making probabilities more honest rather than more aggressive.
- Selective prediction should be evaluated by coverage and not only by top-line accuracy.