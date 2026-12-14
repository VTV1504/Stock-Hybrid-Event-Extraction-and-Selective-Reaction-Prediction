# Adjusted versus Raw Price Audit Revision

- Rows: 237683
- Tickers: 219
- Sources: `{'vnstock': 236543, 'cafef': 1140}`
- Explicit mock rows: 0
- Duplicate ticker/date rows: 0

The stored schema contains one OHLCV series per ticker/date and source metadata, but no explicit `adjusted_close`, `raw_close`, split factor, or corporate-action adjustment factor. The repository therefore cannot verify a dual raw-versus-adjusted convention from the exported file alone.

The main revision experiment uses the existing real-price series exactly as stored and records its SHA-256 hash. A raw-versus-adjusted robustness comparison is BLOCKED because a second independently identified price convention is unavailable. No synthetic reconstruction is attempted.