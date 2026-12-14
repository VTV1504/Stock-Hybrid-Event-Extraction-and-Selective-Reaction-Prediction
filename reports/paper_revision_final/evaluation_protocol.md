# Leakage-Controlled Revision Evaluation Protocol

## Frozen design

The controlling experiment uses 2020-2023 for fitting, the first half of 2024 for sigmoid calibration, the second half of 2024 for class/selection policy thresholds, and 2025+ only for final evaluation. Model and hyperparameter selection use expanding-window folds contained inside training data. Ticker is excluded as a predictor.

Prediction occurs after the ex-right session close because `close_a` and `volume_a` are predictors. This is not an intraday or pre-event forecast. Paper-facing targets are market-adjusted returns at T+1/T+3/T+7/T+10 with a fixed +/-1% neutral zone. T+1 is not reported for learned models because authorized calibration partitions lack two classes.

T+7 is a versioned supplementary post-hoc amendment requested because the paper uses that horizon. It follows the same frozen split, feature, target, calibration, threshold, purge, and embargo rules, but it was specified after the original revision-v1 final-test access. T+5 remains in the immutable r2 experiment audit trail and is excluded from the final paper-facing tables.

## Reproduction

```text
python scripts/revision_audit.py
python scripts/run_revision_experiments.py --config configs/revision_evaluation.json --experiment-id revision-v1-clean-20260826-r2
python scripts/run_revision_experiments.py --config configs/revision_evaluation_t7_posthoc.json --experiment-id revision-v1-1-posthoc-t7-20260827
python scripts/run_neutral_zone_sensitivity.py
python scripts/run_revision_temporal_analyses.py
python scripts/write_revision_component_audits.py
python -m unittest tests.test_revision_protocol -v
python scripts/build_revision_completion_report.py
```

Do not rerun the controlling experiment to choose a better result after reading 2025+ outcomes. New hypotheses require a versioned protocol and genuinely later out-of-time data.

Controlling dataset SHA-256: `16e563782bd5352b8469ec8c7bd2667b1a64243a61cefe5bbd561f0ec0ccca86`
Price dataset SHA-256: `6cfcbcdd2b8aca02e8ff87e2b864b1bd5d97a34287f00c903f274d6da88867b9`
Config SHA-256: `04a04c25a6783ceaa29e814ffa934c32cd4ba2dedf493d4a9341ba8b775c4240`
T+7 dataset SHA-256: `a43995fc14c9faa792fbdc54a426e10eee8b1575b3436b622eea2064921cd7ab`