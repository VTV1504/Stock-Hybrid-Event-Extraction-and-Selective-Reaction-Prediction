# Market-benchmark sensitivity, round 2

Status: **PARTIAL** for construction/provenance audit; **BLOCKED** for a verified alternative-index or raw/adjusted sensitivity. No benchmark was selected from final-test performance, and no replacement result was manufactured.

## Controlling construction

`src/labels/advanced_labeling.py` groups/sorts the observed ticker dates, computes close divided by that ticker's previous observed close minus one, averages available returns by date, and compounds the daily cross-sectional means. The horizon return is a market-session-union level ratio, not a mean of independently computed ticker horizon returns. This equal-weighted available-price-universe series is **used as a market proxy**, not described as VN-Index, total return or a fitted market-model residual.

The controlling real-price file has 237,683 rows and 219 tickers, spanning 2 January 2020 to 20 May 2026: 236,543 vnstock and 1,140 CafeF rows. It contains no explicit mock rows, duplicate ticker/date pairs or missing closes. Daily contributors have median 149 and maximum 205. The initial zero-contributor date is assigned zero return. Missing ticker sessions are not filled onto a common calendar; a later observed close can therefore span several sessions while entering one daily mean. The 1,174 observed gaps longer than seven calendar days include holidays as well as sparse coverage and cannot all be labeled missing exchange sessions.

The round-1 `audit/benchmark_target_verification.csv` recomputes stock, proxy and abnormal returns for all four confirmatory horizons, with agreement within 1e-10 and matching missingness. That checks arithmetic only. Retrospective universe selection, variable constituents, inclusion of the event stock, and unknown adjustment conventions remain limitations.

## Adjustment provenance

`src/collectors/vnstock_price_collector.py` uses VCI daily history through vnstock and a CafeF `pricehistory.ashx` fallback. The generic normalization accepts provider close aliases, including adjusted-close aliases, but exports only generic OHLCV, source and mock status. Original provider column identity, DataFrame metadata and adjustment factors are not retained. The exported file has no independently identifiable raw/adjusted pair. Neither generic `price_source=vnstock` nor the absence of mock rows proves a particular adjustment convention.

Primary documentation was checked on 12 November 2026. Current [vnstock version documentation](https://www.vnstocks.com/docs/vnstock/lich-su-phien-ban) and [data-access version notes](https://www.vnstocks.com/docs/goi-quyen-su-dung/lich-su-phien-ban) describe evolving APIs and adjustment functionality. They do not retrospectively certify this frozen export's particular provider/version/field mapping. The [CafeF historical table](https://cafef.vn/du-lieu/lich-su-giao-dich-symbol-nhc/trang-1-0-tab-1.chn) presents closing and adjusted-price columns separately, reinforcing the need to retain that distinction; its present display does not identify which historical response field produced the stored generic close. No statement from an unrelated provider or security ticker is used to certify VCI conventions.

## Alternative-index gate

There are no VNINDEX/VN-INDEX observations in the controlling real-price artifact and no verified, time-aligned index/adjustment artifact in the supplied benchmark evidence. Current online data or an unverified index series would not resolve historical adjustment provenance. No new prices were crawled. The legacy price file is not an approved substitute for the frozen real-price artifact.

Accordingly, alternative-benchmark label agreement, prevalence shift, BAcc, ROC-AUC and PR-AUC are **unavailable**, not zero. To conduct the comparison, first obtain a source/versioned index series with documented price-versus-total-return convention, dates, units and corporate-action treatment; define common event rows and alignment without viewing comparative outcomes. Fit/calibrate only authorized chronological partitions and report the old-test result as retrospective sensitivity. Preserve the original proxy results and assess generalization on a new locked period. Neutral-zone sensitivity is not a substitute for benchmark sensitivity.
