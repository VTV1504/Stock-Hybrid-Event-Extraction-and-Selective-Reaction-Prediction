# Calibration Revision

Each base model is fitted on 2020-2023 only. A separate sigmoid calibrator is fitted on the first 2024 calibration segment. Classification and abstention thresholds are selected on the later 2024 policy segment. The 2025+ final test is transformed once after all choices are frozen.

| model | horizon | calibration_fit_n | calibration_policy_n | raw_brier | final_brier_score | raw_ece | calibrated_ece |
| --- | --- | --- | --- | --- | --- | --- | --- |
| majority_class | 7 | 71 | 43 | 0.22755173987256452 | 0.22755173987256452 | 0.03310983242741333 | 0.03310983242741333 |
| event_prior | 7 | 71 | 43 | 0.23106687596753386 | 0.22912997850134487 | 0.04880495945971599 | 0.035878486016574146 |
| logistic_regression | 7 | 71 | 43 | 0.4712673992615767 | 0.28958895457147976 | 0.4584782556056527 | 0.20803598974066118 |
| random_forest | 7 | 71 | 43 | 0.23717544609032545 | 0.22466411791302351 | 0.10854621648098466 | 0.008748581931968442 |
| xgboost | 7 | 71 | 43 | 0.23896110736579354 | 0.22765953056660512 | 0.09072322097836256 | 0.0578879883849015 |