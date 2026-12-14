# Horizon/Split Model Matrix

This report was generated from existing processed datasets only. No news crawling, extraction, LLM call, price collection, or feature rebuild was run.

## Completeness Matrix

| horizon | subset | split_kind | trained_models | total_rows | samples | train_rows | test_rows | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+1 | all_events_full | random | 4 | 4 | 1079 | 863 | 216 |  |
| T+1 | all_events_full | time | 4 | 4 | 1079 | 658 | 421 |  |
| T+1 | bearish_pretrend | random | 4 | 4 | 228 | 182 | 46 |  |
| T+1 | bearish_pretrend | time | 4 | 4 | 228 | 179 | 49 |  |
| T+1 | cash_dividend | random | 4 | 4 | 107 | 85 | 22 |  |
| T+1 | cash_dividend | time | 4 | 4 | 107 | 45 | 62 |  |
| T+1 | mixed_event_bearish_pretrend | random | 4 | 4 | 177 | 141 | 36 |  |
| T+1 | mixed_event_bearish_pretrend | time | 4 | 4 | 177 | 141 | 36 |  |
| T+1 | rights_issue | random | 4 | 4 | 116 | 92 | 24 |  |
| T+1 | rights_issue | time | 4 | 4 | 116 | 52 | 64 |  |
| T+10 | all_events_full | random | 4 | 4 | 2107 | 1685 | 422 |  |
| T+10 | all_events_full | time | 4 | 4 | 2107 | 1190 | 917 |  |
| T+10 | bearish_pretrend | random | 4 | 4 | 325 | 260 | 65 |  |
| T+10 | bearish_pretrend | time | 4 | 4 | 325 | 263 | 62 |  |
| T+10 | cash_dividend | random | 4 | 4 | 179 | 143 | 36 |  |
| T+10 | cash_dividend | time | 4 | 4 | 179 | 77 | 102 |  |
| T+10 | mixed_event_bearish_pretrend | random | 4 | 4 | 274 | 219 | 55 |  |
| T+10 | mixed_event_bearish_pretrend | time | 4 | 4 | 274 | 228 | 46 |  |
| T+10 | rights_issue | random | 4 | 4 | 169 | 135 | 34 |  |
| T+10 | rights_issue | time | 4 | 4 | 169 | 74 | 95 |  |
| T+3 | all_events_full | random | 4 | 4 | 1682 | 1345 | 337 |  |
| T+3 | all_events_full | time | 4 | 4 | 1682 | 969 | 713 |  |
| T+3 | bearish_pretrend | random | 4 | 4 | 266 | 212 | 54 |  |
| T+3 | bearish_pretrend | time | 4 | 4 | 266 | 219 | 47 |  |
| T+3 | cash_dividend | random | 4 | 4 | 134 | 107 | 27 |  |
| T+3 | cash_dividend | time | 4 | 4 | 134 | 59 | 75 |  |
| T+3 | mixed_event_bearish_pretrend | random | 4 | 4 | 221 | 176 | 45 |  |
| T+3 | mixed_event_bearish_pretrend | time | 4 | 4 | 221 | 186 | 35 |  |
| T+3 | rights_issue | random | 4 | 4 | 138 | 110 | 28 |  |
| T+3 | rights_issue | time | 4 | 4 | 138 | 52 | 86 |  |
| T+7 | all_events_full | random | 4 | 4 | 2015 | 1612 | 403 |  |
| T+7 | all_events_full | time | 4 | 4 | 2015 | 1129 | 886 |  |
| T+7 | bearish_pretrend | random | 4 | 4 | 304 | 243 | 61 |  |
| T+7 | bearish_pretrend | time | 4 | 4 | 304 | 255 | 49 |  |
| T+7 | cash_dividend | random | 4 | 4 | 176 | 140 | 36 |  |
| T+7 | cash_dividend | time | 4 | 4 | 176 | 73 | 103 |  |
| T+7 | mixed_event_bearish_pretrend | random | 4 | 4 | 256 | 204 | 52 |  |
| T+7 | mixed_event_bearish_pretrend | time | 4 | 4 | 256 | 219 | 37 |  |
| T+7 | rights_issue | random | 4 | 4 | 165 | 132 | 33 |  |
| T+7 | rights_issue | time | 4 | 4 | 165 | 68 | 97 |  |

## Best Model Per Horizon/Subset/Split

| horizon | subset | split_kind | model | samples | train_rows | test_rows | best_threshold | accuracy | precision | recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T+1 | all_events_full | random | LightGBM | 1079 | 863 | 216 | 0.58 | 0.9398148148148148 | 0.9634146341463414 | 0.8876404494382022 | 0.9239766081871345 | 0.9767318411041317 |
| T+1 | all_events_full | time | LightGBM | 1079 | 658 | 421 | 0.18 | 0.6413301662707839 | 0.5528455284552846 | 0.768361581920904 | 0.6430260047281324 | 0.6690747429841623 |
| T+1 | bearish_pretrend | random | LightGBM | 228 | 182 | 46 | 0.44 | 0.9347826086956522 | 0.9047619047619048 | 0.95 | 0.926829268292683 | 0.9826923076923078 |
| T+1 | bearish_pretrend | time | XGBoost | 228 | 179 | 49 | 0.76 | 0.7551020408163265 | 0.6923076923076923 | 0.5294117647058824 | 0.6 | 0.7095588235294117 |
| T+1 | cash_dividend | random | Random Forest | 107 | 85 | 22 | 0.42 | 0.8181818181818182 | 0.6 | 0.6 | 0.6 | 0.788235294117647 |
| T+1 | cash_dividend | time | XGBoost | 107 | 45 | 62 | 0.12 | 0.7258064516129032 | 0.5 | 0.11764705882352941 | 0.19047619047619047 | 0.47973856209150334 |
| T+1 | mixed_event_bearish_pretrend | random | LightGBM | 177 | 141 | 36 | 0.68 | 0.9722222222222222 | 1.0 | 0.9411764705882353 | 0.9696969696969697 | 0.9876160990712074 |
| T+1 | mixed_event_bearish_pretrend | time | Logistic Regression | 177 | 141 | 36 | 0.52 | 0.7777777777777778 | 0.6111111111111112 | 0.9166666666666666 | 0.7333333333333333 | 0.7743055555555556 |
| T+1 | rights_issue | random | LightGBM | 116 | 92 | 24 | 0.88 | 0.9583333333333334 | 1.0 | 0.9230769230769231 | 0.96 | 0.979020979020979 |
| T+1 | rights_issue | time | Logistic Regression | 116 | 52 | 64 | 0.1 | 0.703125 | 0.7333333333333333 | 0.825 | 0.7764705882352941 | 0.6999999999999998 |
| T+10 | all_events_full | random | LightGBM | 2107 | 1685 | 422 | 0.54 | 0.9407582938388626 | 0.920863309352518 | 0.9014084507042254 | 0.9110320284697508 | 0.9836016096579477 |
| T+10 | all_events_full | time | LightGBM | 2107 | 1190 | 917 | 0.1 | 0.5212649945474372 | 0.4077328646748682 | 0.6946107784431138 | 0.5138427464008859 | 0.5681381662061811 |
| T+10 | bearish_pretrend | random | LightGBM | 325 | 260 | 65 | 0.2 | 0.8307692307692308 | 0.8 | 0.7692307692307693 | 0.7843137254901961 | 0.9270216962524656 |
| T+10 | bearish_pretrend | time | Random Forest | 325 | 263 | 62 | 0.56 | 0.6774193548387096 | 0.3157894736842105 | 0.46153846153846156 | 0.375 | 0.5416012558869703 |
| T+10 | cash_dividend | random | LightGBM | 179 | 143 | 36 | 0.1 | 0.8611111111111112 | 0.7777777777777778 | 0.7 | 0.7368421052631579 | 0.8538461538461539 |
| T+10 | cash_dividend | time | LightGBM | 179 | 77 | 102 | 0.14 | 0.6078431372549019 | 0.23809523809523808 | 0.1724137931034483 | 0.2 | 0.3665564478034955 |
| T+10 | mixed_event_bearish_pretrend | random | XGBoost | 274 | 219 | 55 | 0.16 | 0.8727272727272727 | 0.7777777777777778 | 0.9545454545454546 | 0.8571428571428571 | 0.9462809917355373 |
| T+10 | mixed_event_bearish_pretrend | time | XGBoost | 274 | 228 | 46 | 0.86 | 0.8695652173913043 | 1.0 | 0.25 | 0.4 | 0.5263157894736843 |
| T+10 | rights_issue | random | XGBoost | 169 | 135 | 34 | 0.12 | 0.9117647058823529 | 0.9285714285714286 | 0.8666666666666667 | 0.896551724137931 | 0.9298245614035088 |
| T+10 | rights_issue | time | XGBoost | 169 | 74 | 95 | 0.6 | 0.7263157894736842 | 0.6304347826086957 | 0.7631578947368421 | 0.6904761904761905 | 0.6454293628808865 |
| T+3 | all_events_full | random | LightGBM | 1682 | 1345 | 337 | 0.52 | 0.9643916913946587 | 0.9826086956521739 | 0.9186991869918699 | 0.9495798319327731 | 0.9933515690297089 |
| T+3 | all_events_full | time | Random Forest | 1682 | 969 | 713 | 0.4 | 0.6269284712482468 | 0.5311111111111111 | 0.8129251700680272 | 0.6424731182795699 | 0.6699624957381521 |
| T+3 | bearish_pretrend | random | XGBoost | 266 | 212 | 54 | 0.74 | 0.8888888888888888 | 0.8695652173913043 | 0.8695652173913043 | 0.8695652173913043 | 0.9453015427769986 |
| T+3 | bearish_pretrend | time | Logistic Regression | 266 | 219 | 47 | 0.4 | 0.6382978723404256 | 0.48484848484848486 | 1.0 | 0.6530612244897959 | 0.6149193548387096 |
| T+3 | cash_dividend | random | Random Forest | 134 | 107 | 27 | 0.42 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| T+3 | cash_dividend | time | XGBoost | 134 | 59 | 75 | 0.66 | 0.6666666666666666 | 1.0 | 0.038461538461538464 | 0.07407407407407407 | 0.16718995290423863 |
| T+3 | mixed_event_bearish_pretrend | random | XGBoost | 221 | 176 | 45 | 0.24 | 0.8444444444444444 | 0.7916666666666666 | 0.9047619047619048 | 0.8444444444444444 | 0.9027777777777777 |
| T+3 | mixed_event_bearish_pretrend | time | Logistic Regression | 221 | 186 | 35 | 0.3 | 0.6285714285714286 | 0.48 | 1.0 | 0.6486486486486487 | 0.5289855072463768 |
| T+3 | rights_issue | random | XGBoost | 138 | 110 | 28 | 0.1 | 0.9642857142857143 | 0.9230769230769231 | 1.0 | 0.96 | 0.9895833333333334 |
| T+3 | rights_issue | time | Logistic Regression | 138 | 52 | 86 | 0.1 | 0.6046511627906976 | 0.5714285714285714 | 0.7619047619047619 | 0.6530612244897959 | 0.6217532467532467 |
| T+7 | all_events_full | random | LightGBM | 2015 | 1612 | 403 | 0.64 | 0.9652605459057072 | 0.9834710743801653 | 0.9083969465648855 | 0.9444444444444444 | 0.9904860799281545 |
| T+7 | all_events_full | time | LightGBM | 2015 | 1129 | 886 | 0.1 | 0.47742663656884876 | 0.36689419795221845 | 0.7003257328990228 | 0.48152295632698766 | 0.5817060752842427 |
| T+7 | bearish_pretrend | random | XGBoost | 304 | 243 | 61 | 0.24 | 0.8852459016393442 | 0.9545454545454546 | 0.7777777777777778 | 0.8571428571428571 | 0.9074074074074073 |
| T+7 | bearish_pretrend | time | Logistic Regression | 304 | 255 | 49 | 0.18 | 0.5306122448979592 | 0.4523809523809524 | 1.0 | 0.6229508196721312 | 0.47368421052631576 |
| T+7 | cash_dividend | random | XGBoost | 176 | 140 | 36 | 0.34 | 0.8333333333333334 | 0.7777777777777778 | 0.6363636363636364 | 0.7 | 0.7963636363636364 |
| T+7 | cash_dividend | time | LightGBM | 176 | 73 | 103 | 0.18 | 0.5922330097087378 | 0.4 | 0.04878048780487805 | 0.08695652173913043 | 0.41935483870967744 |
| T+7 | mixed_event_bearish_pretrend | random | LightGBM | 256 | 204 | 52 | 0.38 | 0.9423076923076923 | 0.88 | 1.0 | 0.9361702127659575 | 0.9833333333333334 |
| T+7 | mixed_event_bearish_pretrend | time | Logistic Regression | 256 | 219 | 37 | 0.46 | 0.6756756756756757 | 0.47619047619047616 | 0.9090909090909091 | 0.625 | 0.6888111888111887 |
| T+7 | rights_issue | random | XGBoost | 165 | 132 | 33 | 0.1 | 0.9393939393939394 | 0.9333333333333333 | 0.9333333333333333 | 0.9333333333333333 | 0.9888888888888888 |
| T+7 | rights_issue | time | XGBoost | 165 | 68 | 97 | 0.32 | 0.7525773195876289 | 0.6666666666666666 | 0.7692307692307693 | 0.7142857142857143 | 0.6830238726790451 |