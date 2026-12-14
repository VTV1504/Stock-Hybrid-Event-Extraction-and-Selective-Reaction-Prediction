# Event Reaction Learning Summary

## Empirical Event-Type Reactions

| event_type | sample_count | avg_abnormal_return | win_rate | volatility_after_event |
| --- | --- | --- | --- | --- |
| cash_dividend | 210 | -0.0104667174172296 | 0.3476190476190476 | 0.0381662000479152 |
| mixed_dividend | 1987 | -0.0041875026023252 | 0.4021137393054856 | 0.0482856477986247 |
| rights_issue | 206 | 0.0039064092492756 | 0.4805825242718446 | 0.0542849160487911 |
| stock_dividend | 67 | -0.0092793262033854 | 0.373134328358209 | 0.0287602038525259 |

## Most Stable Event Reactions

| event_type | sample_count | win_rate | avg_abnormal_return | volatility_after_event |
| --- | --- | --- | --- | --- |
| rights_issue | 206 | 0.4805825242718446 | 0.0039064092492756 | 0.0542849160487911 |
| mixed_dividend | 1987 | 0.4021137393054856 | -0.0041875026023252 | 0.0482856477986247 |
| stock_dividend | 67 | 0.373134328358209 | -0.0092793262033854 | 0.0287602038525259 |
| cash_dividend | 210 | 0.3476190476190476 | -0.0104667174172296 | 0.0381662000479152 |

## Noisiest Event Reactions

| event_type | sample_count | win_rate | avg_abnormal_return | volatility_after_event |
| --- | --- | --- | --- | --- |
| rights_issue | 206 | 0.4805825242718446 | 0.0039064092492756 | 0.0542849160487911 |
| mixed_dividend | 1987 | 0.4021137393054856 | -0.0041875026023252 | 0.0482856477986247 |
| cash_dividend | 210 | 0.3476190476190476 | -0.0104667174172296 | 0.0381662000479152 |
| stock_dividend | 67 | 0.373134328358209 | -0.0092793262033854 | 0.0287602038525259 |

## Event-Specific Models

| event_model | status | sample_count | coverage | accuracy | precision | recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rights_issue | trained | 116 | 0.1075069508804448 | 0.9166666666666666 | 0.8666666666666667 | 1.0 | 0.9285714285714286 | 0.916083916083916 |
| cash_dividend | trained | 107 | 0.0991658943466172 | 0.8636363636363636 | 0.6666666666666666 | 0.8 | 0.7272727272727273 | 0.8352941176470589 |
| mixed_event_bearish_pretrend | trained | 177 | 0.1640407784986098 | 0.8611111111111112 | 0.8333333333333334 | 0.8823529411764706 | 0.8571428571428571 | 0.9256965944272446 |
| mixed_event | trained | 825 | 0.7645968489341983 | 0.5328467153284672 | 0.4652173913043478 | 0.9553571428571428 | 0.6257309941520468 | 0.6430224867724867 |

## Important Event-Price Features

| event_model | feature | importance | importance_type | intuition |
| --- | --- | --- | --- | --- |
| mixed_event | numeric__volume_a | 20.79435539245605 | gain | Volume shock/liquidity attention before the event. |
| mixed_event | numeric__close_a_minus_1 | 18.8494815826416 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__dividend_yield | 18.471338272094727 | gain | Cash payout intensity relative to stock price. |
| mixed_event | numeric__mixed_event_strength_score | 14.74505615234375 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__volume_a_minus_5 | 14.306650161743164 | gain | Volume shock/liquidity attention before the event. |
| mixed_event | numeric__event_size_score | 13.609611511230469 | gain | Combined event intensity from payout, stock dividend, and issue discount. |
| mixed_event | numeric__market_pre_return_10d | 13.57720184326172 | gain | Pre-event momentum; captures whether the stock was trending before the event. |
| mixed_event | numeric__cash_dividend_rate | 13.337955474853516 | gain | Ticker, event metadata, date context, or price-at-event control. |
| cash_dividend | numeric__mixed_event_strength_score | 12.869482040405272 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__avg_volume_5d_before | 12.708870887756348 | gain | Volume shock/liquidity attention before the event. |
| mixed_event | numeric__event_signal_score | 12.432046890258787 | gain | Composite high-signal proxy from payout, volume, and volatility. |
| mixed_event | numeric__close_a_minus_5 | 12.375765800476074 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__event_quarter | 12.21185302734375 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__market_pre_return_5d | 11.278974533081056 | gain | Pre-event momentum; captures whether the stock was trending before the event. |
| cash_dividend | categorical__ticker_FPT | 11.243408203125 | gain | Ticker, event metadata, date context, or price-at-event control. |

## Research Interpretation

Event types have different empirical reaction profiles. This supports modeling corporate actions with event-specific features rather than only a generic event_type category.

Market context changes the interpretation of an event. For example, a dividend event after a bearish pretrend is not equivalent to the same event after a bullish pretrend.

The most useful XGBoost features are expected to come from payout intensity, dilution pressure, pre-event trend, abnormal volume, and market context. Future prices and labels are excluded from features and are used only for reaction analysis and target construction.

The ex-right date is treated as the event anchor. It aligns the event with the price window but is not a normal predictive feature in the economic sense; the predictive information comes from the event terms and pre-event context observed at or before the anchor.