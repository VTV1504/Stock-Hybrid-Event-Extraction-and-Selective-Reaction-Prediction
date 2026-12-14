# Dataset Quality Report

## Summary

- rows: 2210
- feature_count: 34
- target_column: label_3d_binary
- duplicate_rows: 0
- unique_tickers: 192

## Label Distribution

| label | rows |
| --- | --- |
| 0 | 1242 |
| 1 | 968 |

## Event Type Distribution

| event_type | rows |
| --- | --- |
| mixed_dividend | 1752 |
| rights_issue | 197 |
| cash_dividend | 195 |
| stock_dividend | 66 |

## Missing Value Ratio

| column | missing_ratio |
| --- | --- |
| abnormal_return_3d | 1.0 |
| vnindex_return_3d | 1.0 |
| label_3d_abnormal | 1.0 |
| close_a_plus_10 | 0.029411764705882353 |
| post_return_10d | 0.029411764705882353 |
| stock_return_10d | 0.029411764705882353 |
| post_return_5d | 0.009954751131221719 |
| close_a_plus_5 | 0.009954751131221719 |
| label_5d_binary | 0.009954751131221719 |
| stock_return_5d | 0.009954751131221719 |
| source_url | 0.0 |
| stock_dividend_rate | 0.0 |
| rights_ratio | 0.0 |
| issue_price | 0.0 |
| raw_evidence | 0.0 |
| confidence | 0.0 |
| ex_right_date_inferred | 0.0 |
| ticker | 0.0 |
| exchange | 0.0 |
| company_name | 0.0 |
| event_type | 0.0 |
| event_description | 0.0 |
| ex_right_date | 0.0 |
| record_date | 0.0 |
| payment_date | 0.0 |
| cash_dividend_rate | 0.0 |
| cash_dividend_per_share | 0.0 |
| recovery_notes | 0.0 |
| date_recovery_confidence | 0.0 |
| ex_right_date_recovered | 0.0 |
| event_id | 0.0 |
| source_published_date | 0.0 |
| source_title | 0.0 |
| extraction_method | 0.0 |
| validation_errors | 0.0 |
| validation_status | 0.0 |
| ex_right_date_source | 0.0 |
| parsed_ex_right_date | 0.0 |
| adjusted_event_date | 0.0 |
| close_a_minus_10 | 0.0 |
| close_a_minus_5 | 0.0 |
| adjustment_direction | 0.0 |
| close_a | 0.0 |
| volume_a_plus_3 | 0.0 |
| volume_a | 0.0 |
| volume_a_minus_1 | 0.0 |
| volume_a_minus_5 | 0.0 |
| close_a_plus_1 | 0.0 |
| close_a_plus_3 | 0.0 |
| close_a_minus_3 | 0.0 |
| close_a_minus_1 | 0.0 |
| stock_return_3d | 0.0 |
| stock_return_1d | 0.0 |
| label_3d | 0.0 |
| post_return_1d | 0.0 |
| post_return_3d | 0.0 |
| label_1d_binary | 0.0 |
| label_3d_binary | 0.0 |
| label_3d_neutral | 0.0 |

## Feature Columns

- ticker
- exchange
- company_name
- event_type
- ex_right_date
- record_date
- payment_date
- cash_dividend_rate
- cash_dividend_per_share
- stock_dividend_rate
- rights_ratio
- issue_price
- confidence
- ex_right_date_inferred
- ex_right_date_source
- validation_status
- extraction_method
- source_published_date
- event_id
- ex_right_date_recovered
- date_recovery_confidence
- recovery_notes
- parsed_ex_right_date
- adjusted_event_date
- adjustment_direction
- close_a
- close_a_minus_10
- close_a_minus_5
- close_a_minus_3
- close_a_minus_1
- volume_a_minus_5
- volume_a_minus_1
- volume_a
- volume_a_plus_3
