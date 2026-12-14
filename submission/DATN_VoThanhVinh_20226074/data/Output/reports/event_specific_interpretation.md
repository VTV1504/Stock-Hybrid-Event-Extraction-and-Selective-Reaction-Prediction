# Event-Specific Feature Interpretation

| event_model | feature | importance | importance_type | intuition |
| --- | --- | --- | --- | --- |
| mixed_event | numeric__volume_a | 20.794355392456055 | gain | Volume shock/liquidity attention before the event. |
| mixed_event | numeric__close_a_minus_1 | 18.8494815826416 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__dividend_yield | 18.471338272094727 | gain | Cash payout intensity relative to stock price. |
| mixed_event | numeric__mixed_event_strength_score | 14.74505615234375 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__volume_a_minus_5 | 14.306650161743164 | gain | Volume shock/liquidity attention before the event. |
| mixed_event | numeric__event_size_score | 13.609611511230469 | gain | Combined event intensity from payout, stock dividend, and issue discount. |
| mixed_event | numeric__market_pre_return_10d | 13.577201843261719 | gain | Pre-event momentum; captures whether the stock was trending before the event. |
| mixed_event | numeric__cash_dividend_rate | 13.337955474853516 | gain | Ticker, event metadata, date context, or price-at-event control. |
| cash_dividend | numeric__mixed_event_strength_score | 12.869482040405273 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__avg_volume_5d_before | 12.708870887756348 | gain | Volume shock/liquidity attention before the event. |
| mixed_event | numeric__event_signal_score | 12.432046890258789 | gain | Composite high-signal proxy from payout, volume, and volatility. |
| mixed_event | numeric__close_a_minus_5 | 12.375765800476074 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__event_quarter | 12.21185302734375 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__market_pre_return_5d | 11.278974533081055 | gain | Pre-event momentum; captures whether the stock was trending before the event. |
| cash_dividend | categorical__ticker_FPT | 11.243408203125 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__market_pre_return_3d | 10.88106918334961 | gain | Pre-event momentum; captures whether the stock was trending before the event. |
| mixed_event | numeric__rolling_mean_return_5d | 10.621162414550781 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__avg_volume_10d_before | 10.050959587097168 | gain | Volume shock/liquidity attention before the event. |
| mixed_event | numeric__volume_ratio_1d | 9.493609428405762 | gain | Volume shock/liquidity attention before the event. |
| mixed_event | numeric__abnormal_pre_return_3d | 9.438427925109863 | gain | Pre-event momentum; captures whether the stock was trending before the event. |
| mixed_event | numeric__cash_dividend_per_share | 9.419073104858398 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event | numeric__close_a_minus_3 | 9.390039443969727 | gain | Ticker, event metadata, date context, or price-at-event control. |
| cash_dividend | numeric__market_pre_return_1d | 9.321854591369629 | gain | Pre-event momentum; captures whether the stock was trending before the event. |
| cash_dividend | numeric__market_pre_return_5d | 8.71954345703125 | gain | Pre-event momentum; captures whether the stock was trending before the event. |
| cash_dividend | numeric__event_signal_score | 8.714985847473145 | gain | Composite high-signal proxy from payout, volume, and volatility. |
| rights_issue | numeric__volume_a_minus_5 | 8.694632530212402 | gain | Volume shock/liquidity attention before the event. |
| cash_dividend | numeric__volume_ratio_1d | 8.40823745727539 | gain | Volume shock/liquidity attention before the event. |
| cash_dividend | numeric__close_a_minus_3 | 7.7845354080200195 | gain | Ticker, event metadata, date context, or price-at-event control. |
| mixed_event_bearish_pretrend | numeric__volume_ratio_1d | 7.719268798828125 | gain | Volume shock/liquidity attention before the event. |
| mixed_event_bearish_pretrend | numeric__event_month | 7.555179595947266 | gain | Ticker, event metadata, date context, or price-at-event control. |
| cash_dividend | numeric__close_a_minus_5 | 7.441924095153809 | gain | Ticker, event metadata, date context, or price-at-event control. |
| rights_issue | numeric__rolling_volatility_5d | 6.858546733856201 | gain | Pre-event volatility; high values indicate noisier price discovery. |
| rights_issue | numeric__event_signal_score | 6.739199161529541 | gain | Composite high-signal proxy from payout, volume, and volatility. |
| mixed_event_bearish_pretrend | numeric__event_signal_score | 6.5999979972839355 | gain | Composite high-signal proxy from payout, volume, and volatility. |
| cash_dividend | numeric__rolling_volatility_5d | 6.472073078155518 | gain | Pre-event volatility; high values indicate noisier price discovery. |
| cash_dividend | numeric__dividend_yield_x_pre_return_5d | 6.468668460845947 | gain | Pre-event momentum; captures whether the stock was trending before the event. |
| cash_dividend | numeric__volume_a_minus_1 | 6.331756591796875 | gain | Volume shock/liquidity attention before the event. |
| cash_dividend | categorical__adjustment_direction_exact | 6.125657558441162 | gain | Ticker, event metadata, date context, or price-at-event control. |
| cash_dividend | numeric__current_dividend_vs_historical_avg | 5.897971153259277 | gain | Current event size compared with historical events for the same ticker. |
| mixed_event_bearish_pretrend | numeric__abnormal_pre_return_5d | 5.875146389007568 | gain | Pre-event momentum; captures whether the stock was trending before the event. |

Financial interpretation should focus on leakage-safe pre-event variables: event size, dividend yield, rights discount, pretrend, volume shock, and market context.