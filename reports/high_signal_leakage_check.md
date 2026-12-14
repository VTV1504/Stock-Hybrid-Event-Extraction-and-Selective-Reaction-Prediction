# High-Signal Leakage Check

## Checked Subset Features

- `bearish_pretrend`: derived from `pre_return_5d`, which uses `close_a` and `close_a_minus_5` only.
- `bullish_pretrend`: derived from `pre_return_5d`, which uses `close_a` and `close_a_minus_5` only.
- `dividend_yield_top25`: derived from dividend fields and `close_a`; no future close is used.
- `mixed_bullish_pretrend`: combines `event_type` and `bullish_pretrend`.
- `market_regime=bullish`: derived from `market_pre_return_10d`, a pre-event market proxy return.

## Explicitly Not Used

- No `close_a_plus_*` columns are used to define subsets.
- No `post_return_*`, `stock_return_*`, `abnormal_return_*`, or `label_*` columns are used to define subsets.
- The main validation target remains `label_abnormal_1d`; subset features are observable at or before event date `a`.

## Residual Risk

- `close_a` is available only at event date close; if the intended trading decision is before close on date `a`, use a stricter feature set in future work.
- `dividend_yield` can be noisy if cash dividend extraction is wrong.
- `market_pre_return_10d` uses an equal-weighted universe proxy, not VNINDEX.