# High-Signal Subset Validation

## bearish_pretrend

- sample_count: 194
- coverage_ratio: 0.2156
- label_distribution: `{0: 112, 1: 82}`
- event_type_distribution: `{'mixed_dividend': 151, 'rights_issue': 20, 'cash_dividend': 19, 'stock_dividend': 4}`
- ticker_count: 64
- year_distribution: `{2020: 3, 2021: 85, 2022: 50, 2023: 8, 2024: 8, 2025: 22, 2026: 18}`

### Main Time Split Metrics

| split_method | train_rows | test_rows | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stratified_random_80_20 | 155 | 39 | 0.7948717948717948 | 0.75 | 0.75 | 0.75 | 0.8722826086956522 |

### Confusion Matrix

| actual | pred_0 | pred_1 |
| --- | --- | --- |
| actual_0 | 19 | 4 |
| actual_1 | 4 | 12 |

- top_20_tickers: `{'VGC': 11, 'DBC': 8, 'QNS': 8, 'IDC': 8, 'HCM': 7, 'EIB': 7, 'FPT': 6, 'GEX': 6, 'PMS': 6, 'IJC': 5, 'HTC': 5, 'VND': 5, 'SAF': 5, 'DCM': 5, 'LPB': 4, 'LBM': 4, 'PMC': 4, 'PVS': 4, 'ICG': 3, 'DHA': 3}`

## bullish_pretrend

- sample_count: 320
- coverage_ratio: 0.3556
- label_distribution: `{0: 222, 1: 98}`
- event_type_distribution: `{'mixed_dividend': 238, 'rights_issue': 37, 'cash_dividend': 36, 'stock_dividend': 9}`
- ticker_count: 76
- year_distribution: `{2021: 112, 2022: 62, 2023: 25, 2024: 21, 2025: 83, 2026: 17}`

### Main Time Split Metrics

| split_method | train_rows | test_rows | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| time_split_adjusted_event_date | 220 | 100 | 0.69 | 0.4583333333333333 | 0.3793103448275862 | 0.41509433962264153 | 0.6600291403593977 |

### Confusion Matrix

| actual | pred_0 | pred_1 |
| --- | --- | --- |
| actual_0 | 58 | 13 |
| actual_1 | 18 | 11 |

- top_20_tickers: `{'PMC': 19, 'FPT': 15, 'BMP': 14, 'VHC': 12, 'MBB': 12, 'IDC': 9, 'QNS': 9, 'GEE': 8, 'DHG': 8, 'VRG': 8, 'SHB': 8, 'SBH': 8, 'TCB': 8, 'TMG': 7, 'HPP': 7, 'MWG': 7, 'WSB': 7, 'MRF': 6, 'SSB': 6, 'VIB': 6}`

## dividend_yield_top25

- sample_count: 200
- coverage_ratio: 0.2222
- label_distribution: `{0: 140, 1: 60}`
- event_type_distribution: `{'mixed_dividend': 167, 'cash_dividend': 33}`
- ticker_count: 68
- year_distribution: `{2021: 30, 2022: 37, 2023: 17, 2024: 17, 2025: 62, 2026: 37}`

### Main Time Split Metrics

| split_method | train_rows | test_rows | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| time_split_adjusted_event_date | 101 | 99 | 0.6060606060606061 | 0.4523809523809524 | 0.5428571428571428 | 0.4935064935064935 | 0.6535714285714285 |

### Confusion Matrix

| actual | pred_0 | pred_1 |
| --- | --- | --- |
| actual_0 | 41 | 23 |
| actual_1 | 16 | 19 |

- top_20_tickers: `{'PAT': 19, 'PMC': 12, 'DHG': 10, 'BMP': 9, 'HTL': 6, 'MBB': 6, 'DMC': 6, 'HGM': 6, 'VEA': 5, 'VSA': 5, 'FPT': 5, 'SAF': 4, 'PMS': 4, 'MSB': 4, 'TMG': 4, 'CCV': 4, 'GEE': 4, 'GMD': 4, 'WSB': 4, 'ABT': 3}`

## mixed_bullish_pretrend

- sample_count: 238
- coverage_ratio: 0.2644
- label_distribution: `{0: 166, 1: 72}`
- event_type_distribution: `{'mixed_dividend': 238}`
- ticker_count: 72
- year_distribution: `{2021: 94, 2022: 52, 2023: 15, 2024: 15, 2025: 49, 2026: 13}`

### Main Time Split Metrics

| split_method | train_rows | test_rows | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| time_split_adjusted_event_date | 176 | 62 | 0.6774193548387096 | 0.5714285714285714 | 0.19047619047619047 | 0.2857142857142857 | 0.7955865272938443 |

### Confusion Matrix

| actual | pred_0 | pred_1 |
| --- | --- | --- |
| actual_0 | 38 | 3 |
| actual_1 | 17 | 4 |

- top_20_tickers: `{'PMC': 14, 'BMP': 11, 'FPT': 10, 'QNS': 9, 'MBB': 9, 'VRG': 8, 'VHC': 8, 'GEE': 7, 'TCB': 7, 'SBH': 7, 'DHG': 7, 'WSB': 6, 'TMG': 6, 'IDC': 5, 'TLG': 5, 'DGC': 5, 'PDN': 5, 'USD': 5, 'PVC': 5, 'DVP': 4}`

## market_regime=bullish

- sample_count: 451
- coverage_ratio: 0.5011
- label_distribution: `{0: 243, 1: 208}`
- event_type_distribution: `{'mixed_dividend': 316, 'rights_issue': 66, 'cash_dividend': 52, 'stock_dividend': 17}`
- ticker_count: 93
- year_distribution: `{2020: 4, 2021: 163, 2022: 53, 2023: 24, 2024: 26, 2025: 54, 2026: 127}`

### Main Time Split Metrics

| split_method | train_rows | test_rows | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| time_split_adjusted_event_date | 270 | 181 | 0.6298342541436464 | 0.6644295302013423 | 0.853448275862069 | 0.7471698113207547 | 0.5100132625994694 |

### Confusion Matrix

| actual | pred_0 | pred_1 |
| --- | --- | --- |
| actual_0 | 15 | 50 |
| actual_1 | 17 | 99 |

- top_20_tickers: `{'MSB': 26, 'HAH': 19, 'FPT': 15, 'CII': 13, 'MBB': 12, 'VSC': 12, 'SHB': 11, 'VCI': 11, 'VHC': 11, 'PMC': 11, 'CTR': 10, 'HGM': 10, 'IDC': 9, 'VGC': 9, 'PGV': 9, 'VPB': 7, 'MWG': 7, 'LBM': 7, 'TMG': 7, 'CBS': 6}`
