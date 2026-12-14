# Dataset Accounting Revision

## Lineage Counts

| stage | count | definition |
| --- | --- | --- |
| Crawled articles | 1596 | non-empty JSONL records |
| Listing/candidate links | 1596 | rows in CafeF article-link export |
| Validated event rows | 7035 | all validation statuses |
| Recovered event rows | 7035 | conservative recovery output |
| Usable-status recovered events | 7013 | validation_status != invalid |
| Events with parseable ex-right date | 3154 | recovered-event source |
| Event-window rows | 2470 | valid ticker/date/price anchor and required horizon |
| Abnormal full rows | 2470 | includes neutral/missing targets |
| Abnormal T+3 binary rows | 1682 | legacy binary export filtered on T+3 |
| T+7 complete-window rows | 2430 | seven-session return and benchmark available |
| T+7 binary rows | 2015 | T+7 abnormal return outside the +/-1% neutral zone |

## Quality Checks

| check | value |
| --- | --- |
| duplicate validated event_id | 0 |
| duplicate validated ticker/ex_right_date/event_type | 6039 |
| duplicate event-window event_id | 0 |
| duplicate event-window ticker/date/event_type | 1961 |
| duplicate price ticker/date | 0 |
| events missing ticker | 0 |
| events missing/invalid ex_right_date | 3881 |
| window rows missing close_a | 0 |
| window rows missing close_a_plus_10 | 72 |
| unique event tickers | 271 |
| unique window tickers | 199 |
| unique price tickers | 219 |
| event type distribution | {"mixed_dividend": 4898, "cash_dividend": 1163, "rights_issue": 723, "stock_dividend": 251} |
| T+1 abnormal labels | {"neutral": 1391, "0": 636, "1": 443} |
| T+3 abnormal labels | {"0": 1067, "neutral": 788, "1": 615} |
| T+7 abnormal labels | {"0": 1361, "1": 654, "neutral": 415} |
| T+10 abnormal labels | {"0": 1399, "1": 708, "neutral": 291, "<NA>": 72} |

## Reconciliation Notes

Counts are not expected to be strictly one-to-one across stages. One CafeF article can describe several tickers or several corporate-action components. Conversely, rows without a usable ticker/date, rows outside price coverage, and rows without the required future horizon are removed before modeling.

The current event-window count (2470) does not exceed the validated-event count (7035). If a later run produces more windows than source events, the run must retain a source event identifier and explain explicit multi-component expansion; silent row multiplication is not acceptable.

Duplicate counts use `keep=False`, so every member of a duplicate group is counted. Candidate semantic duplicates are reported rather than automatically deleted because repeated announcements for the same ticker/date may represent distinct source records or event components.