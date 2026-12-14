# Final Research Interpretation

## 1. Why All-Event Prediction Is Low

All-event prediction pools multiple economic mechanisms and includes noisy, low-magnitude event reactions. Extraction/date uncertainty and market microstructure noise further dilute signal.

## 2. Why Domain-Zone Filtering Beats Confidence Filtering

Extraction confidence is not aligned with market predictability. Domain zones based on pretrend, payout intensity, and market regime better isolate where abnormal reactions are systematic.

## 3. Subsets Above 75%

| subset_name | sample_count | coverage_ratio | accuracy | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- |
| bearish_pretrend | 194 | 0.21555555555555556 | 0.7948717948717948 | 0.75 | 0.8722826086956522 |

## 4. Most Reliable Current Subset

`bearish_pretrend` is the strongest candidate in this validation run: accuracy=0.795, ROC-AUC=0.872, coverage=0.216.

## 5. Subsets Needing More Validation

Any subset with fewer than two stable yearly folds should be treated as a candidate, not a production rule. The yearly stability CSV is the controlling evidence.

## 6. How To Present >75% Without Overclaiming

State the subset, coverage, time split, yearly stability, and sample count together. Do not present the number as all-event accuracy.

## 7. Limitations

- Some yearly folds have insufficient samples.
- The validation set is still small after selective filtering.
- Market regime uses an equal-weighted proxy because VNINDEX is absent.
- `close_a`-based features assume decisions at or after event-date close unless tightened later.