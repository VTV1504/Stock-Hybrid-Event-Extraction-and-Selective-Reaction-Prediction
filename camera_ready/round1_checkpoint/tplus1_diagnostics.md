# T+1 protocol diagnostics

Status: RESOLVED (accounting and explanation). No learned T+1 model was trained.

| partition | n | negative | positive | prevalence | purged | embargoed | missing_outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 601 | 338 | 263 | 0.43760399334442596 | 0 | 0 | 0 |
| calibration_fit | 22 | 22 | 0 | 0.0 | 5 | 0 | 0 |
| calibration_policy | 22 | 19 | 3 | 0.13636363636363635 | 8 | 0 | 0 |
| final_test | 384 | 217 | 167 | 0.4348958333333333 | 0 | 0 | 37 |

Counts are reproduced from the SHA-256-matched full dataset using the unchanged frozen split. Early 2024 fits sigmoid calibration; late 2024 selects classification and abstention thresholds. Calibration-fit contains 22 negative and no positive outcomes. Policy-selection contains 19 negative and three positive outcomes. Thus only calibration-fit is single-class: the configured sigmoid fit cannot estimate a two-class response, while the subsequent policy set is small and imbalanced, not single-class. The training-majority baseline remains identifiable. No 2025-2026 observations are borrowed, no partitions are merged, and no neutral threshold is changed.

The maximum-horizon session-union guard also excludes final events without a T+10 endpoint, even for T+1. This is an implemented sample restriction, not missing T+1 labels.

A future protocol could prespecify a longer, earlier calibration period or fixed uncalibrated thresholds before accessing a new final test. Applying it to the present test would be exploratory only.
