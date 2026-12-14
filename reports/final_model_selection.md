# Final Model Selection

- best_accuracy: 0.6715 (event_type_mixed_event 1d)
- best_f1: 0.6329 (all_events_full 1d)
- best_roc_auc: 0.6866 (event_type_mixed_event 1d)
- best_threshold: 0.26
- best_event_subset: all_events_full
- best_horizon: 1d

## Best Configuration

```json
{
  "max_depth": 2,
  "learning_rate": 0.03,
  "n_estimators": 150,
  "subsample": 0.8,
  "colsample_bytree": 0.8,
  "min_child_weight": 1,
  "gamma": 0.5,
  "reg_alpha": 0.0,
  "reg_lambda": 1.0,
  "scale_pos_weight": 1.4736842105263157,
  "random_state": 42,
  "eval_metric": "logloss",
  "n_jobs": 2,
  "cv_f1": 0.7131778790315376
}
```