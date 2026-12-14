# Event Stock Reaction Pipeline

Pipeline thu thập bài viết CafeF theo khoảng ngày, trích xuất sự kiện tài chính và tạo dữ liệu giá cổ phiếu demo để phục vụ xây dựng dataset.

## Modules

- `src/cafef_listing_crawler.py`
  - Quét các trang listing CafeF như `co-tuc`, `thi-truong-chung-khoan`, `doanh-nghiep`.
  - Lọc bài theo keyword liên quan đến cổ tức, lịch chốt quyền, quyền mua, phát hành thêm.
  - Lọc theo `start_date <= published_date <= end_date`.
  - Khử trùng lặp URL và dừng phân trang khi bài đã cũ hơn `start_date`.

- `src/data_ingestion/cafef_article.py`
  - Crawl nội dung từng bài CafeF theo URL.
  - Có hàm `crawl_urls_safe(...)` để một bài lỗi không làm hỏng cả pipeline.

- `src/extraction/rule_extractor.py`
  - Extractor rule-based ban đầu để smoke test.

- `src/price_collector.py`
  - Interface thu thập OHLCV: `ticker, date, open, high, low, close, volume`.
  - Mặc định dùng mock data để pipeline chạy được khi chưa có API thật.
  - Sau này có thể thay provider bằng VNStock, CafeF, FireAnt hoặc Vietstock.

- `src/llm_extractor.py`
  - Interface trích xuất event bằng LLM theo schema cố định.
  - Khi chưa cấu hình LLM provider/API key, tự fallback sang rule-based extractor để pipeline không crash.
  - Có cache raw response tại `data/cache/llm_extractions/`.

- `src/llm_providers/gemma_local_provider.py`
  - Provider local tương thích Ollama API.
  - Mặc định gọi `http://localhost:11434/api/generate` với model `gemma4:e2b`.

- `src/event_validator.py`
  - Validate event type, định dạng ngày, quan hệ ngày và logic nghiệp vụ.
  - Gắn thêm `validation_status` và `validation_errors` cho từng event.

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy pipeline theo khoảng ngày

### Các chế độ chạy hiện tại

Smoke test nhanh:

```bash
python run_pipeline.py --mode smoke --extractor-type llm --llm-policy fallback --overwrite
```

Full nhanh, không dùng LLM:

```bash
python run_pipeline.py --mode full --start-date 2020-01-01 --end-date 2026-05-20 --source cafef --llm-policy never --max-pages 100 --overwrite
```

Full hybrid khuyến nghị:

```bash
python run_pipeline.py --mode full --start-date 2020-01-01 --end-date 2026-05-20 --source cafef --extractor-type llm --llm-policy fallback --max-pages 100 --max-llm-calls 100 --overwrite
```

Full LLM always, chỉ để thử nghiệm nhỏ:

```bash
python run_pipeline.py --mode full --start-date 2026-03-01 --end-date 2026-03-31 --source cafef --extractor-type llm --llm-policy always --max-pages 5 --max-articles 20 --overwrite
```

`--mode full` không dùng URL mẫu và không dùng ticker hard-code. URL được lấy từ CafeF listing theo `start_date/end_date`, ticker được lấy từ `data/processed/extracted_events_validated.csv`.

Chạy bằng CLI:

```bash
python run_pipeline.py --start-date 2026-03-01 --end-date 2026-03-31 --source cafef
```

Giới hạn số trang listing mỗi chuyên mục:

```bash
python run_pipeline.py --start-date 2026-03-01 --end-date 2026-03-31 --source cafef --max-pages 20
```

Truyền ticker thủ công cho bước lấy giá:

```bash
python run_pipeline.py --start-date 2026-03-01 --end-date 2026-03-31 --source cafef --tickers FPT,VNM,HPG
```

Chọn extractor:

```bash
python run_pipeline.py --start-date 2026-03-01 --end-date 2026-03-31 --source cafef --extractor rule_based
python run_pipeline.py --start-date 2026-03-01 --end-date 2026-03-31 --source cafef --extractor llm
python run_pipeline.py --extractor-type llm --start-date 2020-01-01 --end-date 2026-05-20
```

Mặc định pipeline dùng hybrid rule-first:

```bash
python run_pipeline.py --start-date 2026-03-01 --end-date 2026-03-31 --llm-policy fallback
```

Các policy:

- `--llm-policy never`: chỉ dùng rule-based, không gọi LLM.
- `--llm-policy always`: gọi LLM cho mọi bài.
- `--llm-policy fallback`: rule-based trước, chỉ gọi LLM khi bài khó như thiếu ticker, thiếu `ex_right_date`, `event_type=unknown`, hoặc validation invalid.

Giới hạn số lần gọi LLM trong một lần chạy:

```bash
python run_pipeline.py --start-date 2026-03-01 --end-date 2026-03-31 --llm-policy fallback --max-llm-calls 50
```

Trong fallback mode, LLM chỉ nhận title và các snippet liên quan, không nhận toàn bộ bài nếu không cần. Snippet được lọc theo keyword như `cổ tức`, `chốt quyền`, `ngày giao dịch không hưởng quyền`, `ngày đăng ký cuối cùng`, `quyền mua`, `phát hành`, `tỷ lệ`, `thanh toán`, `đồng/cp`, `cổ phiếu`.

`--extractor rule_based` là alias cũ cho `--llm-policy never`; `--extractor llm` là alias cũ cho `--llm-policy always`.

## Cấu hình Gemma local qua Ollama-compatible API

Cài local runtime tương thích Ollama, sau đó pull model nếu runtime hỗ trợ:

```bash
ollama pull gemma4:e2b
```

Chạy local server:

```bash
ollama serve
```

Tạo file `.env`:

```env
LLM_PROVIDER=gemma_local
GEMMA_LOCAL_MODEL=gemma4:e2b
GEMMA_LOCAL_ENDPOINT=http://127.0.0.1:11434/api/generate
GEMMA_LOCAL_TIMEOUT=120
```

Chạy pipeline bằng LLM local:

```bash
python run_pipeline.py --extractor-type llm --start-date 2020-01-01 --end-date 2026-05-20
```

Smoke test provider:

```bash
python scripts/test_gemma_local_provider.py
```

Nếu server local chưa chạy, provider sẽ báo lỗi rõ ràng và pipeline sẽ fallback sang rule-based extractor. LLM chỉ dùng để trích xuất JSON sự kiện, không dùng để dự đoán tăng/giảm giá cổ phiếu.

Nếu không truyền `--start-date` hoặc `--end-date`, chương trình sẽ hỏi từ bàn phím:

```text
Nhap start_date (YYYY-MM-DD): 2026-03-01
Nhap end_date (YYYY-MM-DD): 2026-03-31
```

`run_cafef_demo.py` hiện là wrapper gọi cùng pipeline mới:

```bash
python run_cafef_demo.py --start-date 2026-03-01 --end-date 2026-03-31
```

## Fallback test nhanh

Pipeline chính không còn dùng URL bài viết hard-code. Nếu cần test nhanh khi listing không trả link, bật fallback mẫu:

```bash
python run_pipeline.py --start-date 2026-03-01 --end-date 2026-03-31 --fallback-sample-url
```

## Keyword filter

Crawler chỉ giữ bài có tiêu đề chứa một trong các keyword:

- `lịch chốt quyền`
- `chốt quyền`
- `cổ tức`
- `trả cổ tức`
- `quyền mua`
- `phát hành thêm`
- `ngày giao dịch không hưởng quyền`
- `ngày đăng ký cuối cùng`

Mục tiêu là bỏ qua bài nhận định thị trường chung không liên quan đến sự kiện cổ tức/quyền mua.

## Kiểm tra ngày

- Ngày phải có định dạng `YYYY-MM-DD`.
- `start_date` phải nhỏ hơn hoặc bằng `end_date`.
- Ví dụ hợp lệ: `2026-03-01` đến `2026-03-31`.
- Ví dụ không hợp lệ: `2026/03/01`, `01-03-2026`, hoặc `2026-03-31` đến `2026-03-01`.

## Output

Listing crawler:

- `data/raw/cafef_article_links.csv`
  - `title`
  - `url`
  - `published_date`
  - `source_listing_url`

Article crawler:

- `data/raw/cafef_articles.jsonl`
  - `source`
  - `url`
  - `title`
  - `published_at`
  - `summary`
  - `body`

## Selective Prediction Output

The final research output is a selective event prediction signal, not a
universal stock direction predictor. The system may deliberately return
`should_predict = false` when an event does not belong to a validated signal
zone.

Generate sample output:

```bash
python scripts/generate_prediction_outputs.py --limit 50
```

Output:

- `outputs/sample_prediction_output.json`

Each event output includes:

- `ticker`
- `event_type`
- `event_date`
- `market_context`
- `signal_zone`
- `should_predict`
- `prediction_horizon`
- `predicted_direction`
- `predicted_probability`
- `confidence_level`
- `coverage_group`
- `expected_accuracy_group`
- `reason`

Signal zones:

- `high_signal`: strongest validated candidate zone. Currently this is mainly
  `bearish_pretrend`. Predictions are allowed but must be reported with
  coverage and stability warnings.
- `medium_signal`: weaker or less stable zones such as `mixed_event` or
  `mixed_bullish_pretrend`. Predictions are cautious research outputs.
- `low_signal`: no stable predictive signal was found for the event regime.
  The system should not force a prediction.

Why some events are not predicted:

- all-event prediction is noisy;
- event types have different financial mechanics;
- model probability confidence is not reliable enough by itself;
- domain-zone filtering is more robust than forcing predictions on every row.

Final research reports:

- `reports/final_evaluation_table.csv`
- `reports/final_evaluation_summary.md`
- `reports/bearish_pretrend_final_validation.md`
- `reports/final_research_findings.md`
- `reports/reaction_analysis_summary.md`
  - `crawled_at`

Event extractor:

- `data/processed/extracted_events_rule_based.jsonl`
- `data/processed/extracted_events_rule_based.csv`
- `data/processed/extracted_events_validated.jsonl`
- `data/processed/extracted_events_validated.csv`

Schema event sau extraction:

| Cột | Mô tả |
| --- | --- |
| `ticker` | Mã cổ phiếu hoặc null |
| `exchange` | Sàn giao dịch hoặc null |
| `company_name` | Tên doanh nghiệp hoặc null |
| `event_type` | `cash_dividend`, `stock_dividend`, `mixed_dividend`, `rights_issue`, `public_offering`, `unknown` |
| `event_description` | Mô tả ngắn của event |
| `announcement_date` | Ngày công bố, `YYYY-MM-DD` hoặc null |
| `ex_right_date` | Ngày giao dịch không hưởng quyền |
| `record_date` | Ngày đăng ký cuối cùng |
| `payment_date` | Ngày thanh toán |
| `cash_dividend_rate` | Tỷ lệ cổ tức tiền mặt dạng decimal, ví dụ `25% -> 0.25` |
| `cash_dividend_per_share` | Số tiền cổ tức mỗi cổ phiếu |
| `stock_dividend_rate` | Tỷ lệ cổ tức cổ phiếu dạng decimal |
| `rights_ratio` | Tỷ lệ quyền mua |
| `issue_price` | Giá phát hành |
| `confidence` | Độ tin cậy từ 0 đến 1 |

Output validated có thêm:

| Cột | Mô tả |
| --- | --- |
| `validation_status` | `valid`, `warning` hoặc `invalid` |
| `validation_errors` | Danh sách lỗi/cảnh báo validation |

Price collector:

- `data/raw/price_data.csv`
- `data/raw/price_data.jsonl`

Schema dữ liệu giá:

| Cột | Mô tả |
| --- | --- |
| `ticker` | Mã cổ phiếu |
| `date` | Ngày giao dịch, định dạng `YYYY-MM-DD` |
| `open` | Giá mở cửa |
| `high` | Giá cao nhất |
| `low` | Giá thấp nhất |
| `close` | Giá đóng cửa |
| `volume` | Khối lượng giao dịch |

## Logging

Khi chạy pipeline, log sẽ hiển thị:

- Số trang listing đã quét.
- Số bài candidate tìm được theo keyword.
- Số bài còn lại sau khi lọc ngày.
- Số URL trùng bị bỏ qua.
- Số bài crawl thành công.
- Số bài crawl lỗi.

## Ghi chú thiết kế

CafeF không cung cấp bộ lọc ngày ổn định trên URL listing, nên crawler dùng pagination và dừng khi các bài có ngày trên trang đã cũ hơn `start_date`. Tham số `--max-pages` mặc định là `50` để tránh crawl vô hạn.

`MockPriceDataProvider` chỉ tạo dữ liệu demo ổn định theo ticker và ngày giao dịch trong tuần. Khi có API thật, tạo provider mới implement `fetch_prices(...)` và truyền provider đó vào `collect_price_data(...)`.
## FireAnt Real Price Collection

FireAnt price collection chi chay lai buoc gia va downstream dataset, khong crawl lai tin tuc, khong extract event, khong goi LLM:

```bash
python run_pipeline.py --resume-from prices --price-source fireant --start-date 2020-01-01 --end-date 2026-05-20 --max-workers 6 --overwrite
```

Output:

- `data/raw/price_data_real.csv`
- `data/raw/price_data.csv` (ban real price duoc copy lai cho downstream)
- `reports/price_data_realism_report.md`
- `reports/price_data_return_distribution.csv`
- `data/processed/event_windows.csv`
- `data/processed/ml_dataset_full.csv`
- `data/processed/ml_dataset_binary.csv`

FireAnt API co the yeu cau authorization. Neu bi `401/403`, cau hinh token trong `.env`:

```env
FIREANT_BEARER_TOKEN=your_fireant_token
```

hoac:

```env
FIREANT_TOKEN=your_fireant_token
```

Real price schema co them:

| Cot | Mo ta |
| --- | --- |
| `price_source` | Nguon gia, vi du `fireant` |
| `is_mock_price` | `false` voi gia that |

`MockPriceDataProvider` chi duoc phep dung cho `--mode smoke`. Full mode khong duoc am tham fallback sang gia mock/synthetic. Neu metadata dataset danh dau `uses_mock_price_data=true`, script training se tu choi train.

## Vnstock Real Price Collection

Vnstock la price source mac dinh cho resume mode. Lenh nay chi crawl lai gia va rebuild downstream, khong crawl lai news, khong extract event, khong goi LLM:

```bash
python run_pipeline.py --resume-from prices --price-source vnstock --start-date 2020-01-01 --end-date 2026-05-20 --max-workers 4 --overwrite
```

Dependency:

```bash
pip install vnstock
```

Collector uu tien `vnstock` voi source `VCI`. Neu mot ticker loi, script thu fallback sang CafeF historical price endpoint that. Neu ca hai nguon deu loi, ticker duoc ghi vao:

- `logs/failed_price_tickers.txt`

Khong co bat ky fallback mock/synthetic nao trong luong nay.

## Leakage-Controlled Revision Evaluation

The reviewer-facing evaluation protocol is versioned separately from legacy
experiments. It uses 2020-2023 for model fitting, 2024 for probability
calibration and policy selection, and 2025+ for final evaluation. A T+10
trading-session purge and a two-session embargo are applied at temporal
boundaries. Final-test outcomes are not used for model, threshold, subgroup,
neutral-zone, or abstention-rule selection.

```bash
python scripts/revision_audit.py
python -m unittest tests.test_revision_protocol -v
python scripts/build_revision_completion_report.py
```

The frozen protocol and result interpretation are documented in:

- `docs/revision_evaluation_protocol.md`
- `reports/revision_technical_completion_report.md`
- `reports/leakage_audit_revision.md`
- `reports/purged_embargo_split_report.md`

Legacy random-split and high-signal subgroup results remain available for
audit, but they must not be combined with the controlling chronological
revision results.
