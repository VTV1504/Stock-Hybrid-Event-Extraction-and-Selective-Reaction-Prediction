# Research Findings

- abnormal benchmark source: `equal_weighted_price_universe_proxy`

## Event Types With Strongest Signal

| experiment | horizon | f1 | roc_auc | accuracy |
| --- | --- | --- | --- | --- |
| event_type_mixed_event | 1 | 0.628099173553719 | 0.6865906084656085 | 0.6715328467153284 |
| event_type_mixed_event | 3 | 0.613013698630137 | 0.6094980055693535 | 0.5687022900763359 |
| event_type_mixed_event | 10 | 0.5727002967359051 | 0.622330952686948 | 0.5795620437956205 |
| event_type_mixed_event | 5 | 0.5146666666666667 | 0.49653803287823906 | 0.3546099290780142 |

## Horizon Ranking

| horizon | f1 | roc_auc | accuracy |
| --- | --- | --- | --- |
| 1 | 0.580130263867318 | 0.6302038604042037 | 0.5559046550179612 |
| 3 | 0.5399277255254225 | 0.575131782172031 | 0.48385748738305767 |
| 10 | 0.5275175745791082 | 0.6103844704935221 | 0.5712754262381761 |
| 5 | 0.47779515389480826 | 0.49072220156209867 | 0.3164659371037083 |

## Most Important Features

| feature | importance | intuition |
| --- | --- | --- |
| numeric__event_quarter | 40.18073654174805 | Ticker, event metadata, date context, or price-at-event control. |
| numeric__close_a_minus_3 | 36.381160736083984 | Ticker, event metadata, date context, or price-at-event control. |
| numeric__rolling_volatility_20d | 35.9611930847168 | Pre-event volatility; high values indicate noisier price discovery. |
| numeric__volume_spike_ratio | 34.34383773803711 | Volume shock/liquidity attention before the event. |
| numeric__volume_ratio_3d | 33.721229553222656 | Volume shock/liquidity attention before the event. |
| numeric__event_size_score | 33.55311584472656 | Combined event intensity from payout, stock dividend, and issue discount. |
| numeric__rolling_mean_return_10d | 32.002986907958984 | Ticker, event metadata, date context, or price-at-event control. |
| numeric__pre_return_10d | 31.58538818359375 | Pre-event momentum; captures whether the stock was trending before the event. |
| numeric__volume_spike_ratio | 31.56561851501465 | Volume shock/liquidity attention before the event. |
| numeric__close_a_minus_1 | 31.525619506835938 | Ticker, event metadata, date context, or price-at-event control. |
| numeric__abnormal_pre_return_5d | 31.02707862854004 | Pre-event momentum; captures whether the stock was trending before the event. |
| numeric__pre_return_5d | 30.97499656677246 | Pre-event momentum; captures whether the stock was trending before the event. |
| numeric__rolling_mean_return_10d | 30.54719352722168 | Ticker, event metadata, date context, or price-at-event control. |
| numeric__pre_return_10d | 30.495559692382812 | Pre-event momentum; captures whether the stock was trending before the event. |
| numeric__rolling_mean_return_10d | 30.467041015625 | Ticker, event metadata, date context, or price-at-event control. |
| numeric__sideways_pretrend | 30.345340728759766 | Ticker, event metadata, date context, or price-at-event control. |
| numeric__event_quarter | 29.628807067871094 | Ticker, event metadata, date context, or price-at-event control. |
| numeric__market_pre_return_10d | 29.46342658996582 | Pre-event momentum; captures whether the stock was trending before the event. |
| numeric__rolling_mean_return_5d | 29.41984748840332 | Ticker, event metadata, date context, or price-at-event control. |
| numeric__sideways_pretrend | 29.402774810791016 | Ticker, event metadata, date context, or price-at-event control. |

## Why Raw Directional Prediction Was Weak

- Raw labels mix stock-specific event reaction with broad market movement.
- Dividend and rights events have heterogeneous mechanics and should not always be pooled.
- Some dates are recovered or inferred, which adds label timing uncertainty.
- Vietnam market microstructure, liquidity, and limit moves can blur short-horizon labels.

## Why Abnormal-Return Labeling Is More Reasonable

- It removes a market-wide component from the target.
- The neutral zone excludes small moves that are likely noise after fees/spreads.
- It better matches the research question: did the event outperform the market, not simply rise.

## Neutral Zone Impact

| horizon | positive | negative | neutral | missing |
| --- | --- | --- | --- | --- |
| 1 | 443 | 636 | 1391 | 0 |
| 3 | 615 | 1067 | 788 | 0 |
| 5 | 614 | 1254 | 577 | 25 |
| 10 | 708 | 1399 | 291 | 72 |

## Event Filtering Impact

| horizon | subset | rows | accuracy | balanced_accuracy | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | full | 1079 | 0.517814726840855 | 0.5824650365842363 | 0.6329113924050633 | 0.6342618319903678 |
| 1 | top_50pct_signal | 688 | 0.3964757709251101 | 0.5664556962025317 | 0.5018181818181818 | 0.5853971748303064 |
| 1 | top_25pct_signal | 363 | 0.6377952755905512 | 0.6511204481792717 | 0.5576923076923077 | 0.6145658263305322 |
| 3 | full | 1682 | 0.5624123422159888 | 0.6104346273115451 | 0.625 | 0.5984162161284562 |
| 3 | top_50pct_signal | 911 | 0.3870967741935484 | 0.5766575529733424 | 0.43934426229508194 | 0.5626794258373207 |
| 3 | top_25pct_signal | 455 | 0.41721854304635764 | 0.6 | 0.4823529411764706 | 0.5299334811529933 |
| 5 | full | 1868 | 0.33377135348226017 | 0.5 | 0.5004926108374385 | 0.5367182282688037 |
| 5 | top_50pct_signal | 1032 | 0.2984126984126984 | 0.5 | 0.45965770171149145 | 0.48457206123038415 |
| 5 | top_25pct_signal | 514 | 0.27906976744186046 | 0.5 | 0.43636363636363634 | 0.44506048387096775 |
| 10 | full | 2107 | 0.5539803707742639 | 0.6006357781863374 | 0.5578378378378378 | 0.5963090970717227 |
| 10 | top_50pct_signal | 1062 | 0.6601307189542484 | 0.6361111111111111 | 0.5 | 0.6385802469135803 |
| 10 | top_25pct_signal | 549 | 0.49142857142857144 | 0.6042486876640419 | 0.47953216374269003 | 0.5843175853018373 |

## Current Limitations

- Dataset size remains modest after neutral filtering and event-type splits.
- Market benchmark is a price-universe proxy when VNINDEX is unavailable.
- Event extraction uncertainty still affects ticker/date/type correctness.
- Sector and liquidity regimes are not yet explicitly modeled.

## Future Work

- Add sector-aware and liquidity-aware modeling.
- Integrate sentiment and article tone as non-price features.
- Study intraday reaction around ex-right dates.
- Add macro and market-regime features.