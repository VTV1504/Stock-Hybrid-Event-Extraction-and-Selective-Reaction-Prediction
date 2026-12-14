# Ex-Right Date Recovery Report

- total events: 7035
- recovered events: 336
- confidence counts: {'low': 3881, 'existing': 2818, 'high': 192, 'medium': 144}
- source counts: {'not_recovered': 3881, 'inferred_from_record_date': 1925, 'explicit': 594, 'ticker_block': 299, 'explicit_gdkhq_in_block': 178, 'previous_trading_day_from_record_date': 144, 'unique_ticker_article': 14}

## Policy

- high confidence: explicit GDKHQ in ticker block or single-ticker article.
- medium confidence: previous trading day inferred from explicit DKCC/record date.
- low confidence: not used for training.