# Abnormal Return Robustness Revision

## Current Target

The controlling target is `AR_h = stock_return_h - market_return_h`, followed by the configured symmetric neutral zone. Future stock and market returns are target-only fields and are excluded from model features.

- Verified VNINDEX series present: False
- Benchmark used by the current dataset when VNINDEX is absent: equal-weighted daily return proxy from the real priced universe.

## Market-Model Robustness

A per-event alpha/beta market-model abnormal return requires a stable benchmark series and a specified pre-event estimation window with sufficient observations. The current artifact has no verified VNINDEX ticker and the published methodology does not fix an alpha/beta estimation window. Implementing one now would change the target methodology after final-test access.

Status: BLOCKED for this revision. No alpha/beta result is fabricated. The clean market-adjusted target and neutral-zone sensitivity remain the reported robustness evidence.