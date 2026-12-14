# Rolling-Origin and Temporal Shift Revision

## Rolling-Origin XGBoost T+3

| test_year | train_n | calibration_fit_n | calibration_policy_n | test_n | test_positive_prevalence | status | selected_candidate | classification_threshold | raw_ece | calibrated_ece | n | positive_prevalence | accuracy | balanced_accuracy | precision | recall | f1 | roc_auc | pr_auc | brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2024 | 747 | 32 | 57 | 100 | 0.08 | ok | n=180,depth=2 | 0.33999999999999997 | 0.22684484273195268 | 0.226659812547525 | 100 | 0.08 | 0.73 | 0.453804347826087 | 0.047619047619047616 | 0.125 | 0.06896551724137931 | 0.7078804347826088 | 0.1520653735632184 | 0.12510495179331338 |
| 2025 | 853 | 57 | 28 | 235 | 0.16595744680851063 | ok | n=300,depth=3 | 0.1 | 0.19168165985574118 | 0.07515195605035906 | 235 | 0.16595744680851063 | 0.5361702127659574 | 0.5062794348508635 | 0.16981132075471697 | 0.46153846153846156 | 0.2482758620689655 | 0.5049712192569336 | 0.2089844619888097 | 0.1448772133049744 |
| 2026 | 958 | 127 | 106 | 434 | 0.5506912442396313 | ok | n=300,depth=3 | 0.27 | 0.20688742308229344 | 0.38964376821516533 | 434 | 0.5506912442396313 | 0.47235023041474655 | 0.5124235597038944 | 0.6086956521739131 | 0.11715481171548117 | 0.19649122807017544 | 0.4875013410578264 | 0.5476688495913977 | 0.4030118906914913 |

Each fold uses earlier years for model fitting, the immediately preceding year for sigmoid calibration and threshold policy, and the named year only for evaluation. No random-split fallback is used.

## Largest Observed Distribution Shifts

| comparison | feature | type | drift_metric | value |
| --- | --- | --- | --- | --- |
| final_test_2025_plus | confidence | numeric | smd | 1.8960209679517042 |
| calibration_2024 | event_quarter | numeric | smd | 1.1442012375248545 |
| calibration_2024 | event_month | numeric | smd | 1.0744327652998678 |
| calibration_2024 | cash_dividend_rate | numeric | smd | 0.9799737086640368 |
| calibration_2024 | dividend_yield | numeric | smd | 0.9799737086640368 |
| calibration_2024 | close_a_minus_3 | numeric | smd | 0.8443168836586735 |
| calibration_2024 | close_a_minus_10 | numeric | smd | 0.8420281733382409 |
| calibration_2024 | close_a_minus_5 | numeric | smd | 0.8357537727885239 |
| calibration_2024 | close_a_minus_1 | numeric | smd | 0.8277636550570147 |
| final_test_2025_plus | event_month | numeric | smd | -0.8265298643331968 |
| calibration_2024 | close_a | numeric | smd | 0.7821444799217543 |
| final_test_2025_plus | stock_dividend_rate_normalized | numeric | smd | 0.7748661600315612 |
| final_test_2025_plus | stock_dividend_rate | numeric | smd | 0.7748661600315612 |
| calibration_2024 | rolling_volatility_10d | numeric | smd | -0.7069738473735038 |
| calibration_2024 | rolling_volatility_20d | numeric | smd | -0.7069738473735038 |
| calibration_2024 | days_since_previous_event | numeric | smd | 0.6924287386501625 |
| final_test_2025_plus | close_a_minus_10 | numeric | smd | 0.6764390263441082 |
| final_test_2025_plus | close_a_minus_5 | numeric | smd | 0.668628693942577 |
| final_test_2025_plus | close_a_minus_1 | numeric | smd | 0.663004311117517 |
| final_test_2025_plus | close_a_minus_3 | numeric | smd | 0.6611574461213088 |

Numeric drift is reported as standardized mean difference; categorical drift is total-variation distance. These diagnostics are descriptive and do not trigger post-test feature or subgroup changes.