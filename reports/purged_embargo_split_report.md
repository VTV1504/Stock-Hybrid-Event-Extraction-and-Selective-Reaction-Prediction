# Purged and Embargoed Split Report

The split uses the union of observed trading sessions. Every retained pre-test outcome window must finish inside its authorized partition. Purging uses the maximum T+10 horizon even for shorter targets; the configured embargo is two trading sessions.

- Train: 2020-01-01 through 2023-12-31
- Calibration fit: first half of 2024
- Calibration policy selection: second half of 2024
- Final test: 2025-01-01 through 2026-05-20
- Maximum outcome horizon: T+10 trading sessions
- Purge: 10 trading sessions
- Embargo: 2 trading sessions

| horizon | partition | original | purged | embargoed | missing_outcome | final | event_min | event_max | outcome_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | train | 601 | 0 | 0 | 0 | 601 | 2020-12-30 | 2023-11-09 | 2023-11-23 |
| 1 | calibration_fit | 27 | 5 | 0 | 0 | 22 | 2024-01-31 | 2024-05-23 | 2024-06-06 |
| 1 | calibration_policy | 30 | 8 | 0 | 0 | 22 | 2024-07-04 | 2024-12-05 | 2024-12-19 |
| 1 | final_test | 421 | 0 | 0 | 37 | 384 | 2025-01-09 | 2026-05-05 | 2026-05-19 |
| 3 | train | 854 | 1 | 0 | 0 | 853 | 2020-12-30 | 2023-11-20 | 2023-12-04 |
| 3 | calibration_fit | 75 | 14 | 4 | 0 | 57 | 2024-01-22 | 2024-06-03 | 2024-06-17 |
| 3 | calibration_policy | 40 | 11 | 1 | 0 | 28 | 2024-07-04 | 2024-12-05 | 2024-12-19 |
| 3 | final_test | 713 | 0 | 0 | 37 | 676 | 2025-01-07 | 2026-05-05 | 2026-05-19 |
| 7 | train | 989 | 0 | 0 | 0 | 989 | 2020-12-30 | 2023-12-11 | 2023-12-25 |
| 7 | calibration_fit | 83 | 12 | 0 | 0 | 71 | 2024-01-22 | 2024-06-03 | 2024-06-17 |
| 7 | calibration_policy | 57 | 13 | 1 | 0 | 43 | 2024-07-04 | 2024-12-12 | 2024-12-26 |
| 7 | final_test | 886 | 0 | 0 | 29 | 857 | 2025-01-07 | 2026-05-05 | 2026-05-19 |
| 10 | train | 1045 | 1 | 0 | 0 | 1044 | 2020-12-30 | 2023-12-11 | 2023-12-25 |
| 10 | calibration_fit | 87 | 14 | 0 | 0 | 73 | 2024-01-22 | 2024-06-03 | 2024-06-17 |
| 10 | calibration_policy | 58 | 8 | 1 | 0 | 49 | 2024-07-04 | 2024-12-12 | 2024-12-26 |
| 10 | final_test | 917 | 0 | 0 | 0 | 917 | 2025-01-09 | 2026-05-05 | 2026-05-19 |

The zero embargo removals in some partitions mean that no observation fell inside the configured post-boundary interval; it does not mean the embargo guard was disabled. Sixteen protocol tests verify ordering, purge, embargo, non-overlapping outcome windows, and T+7 metadata exclusion.