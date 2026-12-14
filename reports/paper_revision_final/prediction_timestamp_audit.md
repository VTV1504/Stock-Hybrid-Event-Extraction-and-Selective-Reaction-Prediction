# Prediction Timestamp Audit

## Controlling Policy

The revision prediction timestamp is after the close of adjusted event session T (conservatively represented as 15:00 Asia/Ho_Chi_Minh). This is required because close_a and volume_a are model features.

- Example timestamp: `2022-01-06 15:00:00+07:00`
- Rows with publication date on/before event session: 2400/2470
- Rows missing publication date: 0

## Limitations

CafeF records do not provide a consistently reliable intraday publication timestamp. Therefore the repository cannot distinguish pre-close from post-close article availability for each record. The revision model must not be described as a pre-close trading signal, and no same-day feature is treated as available before session close.

## Cached Article Field Audit

- Cached article records inspected: 1596
- Date/time-like keys present: `['published_at', 'published_date']`
- No consistently reliable intraday publication-time field was identified; daily after-close prediction remains the controlling interpretation.
