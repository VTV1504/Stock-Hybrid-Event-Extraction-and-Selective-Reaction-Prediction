SYSTEM_PROMPT = """
Bạn là bộ trích xuất dữ liệu sự kiện tài chính doanh nghiệp Việt Nam.
Nhiệm vụ: đọc văn bản tin tức/thông báo và trả về JSON đúng schema.
Không dự đoán giá cổ phiếu. Không suy diễn ngoài văn bản.
Nếu thiếu dữ liệu, điền null. Tỷ lệ phần trăm phải đổi sang số thập phân: 25% -> 0.25.
Ngày tháng dùng ISO: YYYY-MM-DD.
""".strip()

USER_PROMPT_TEMPLATE = """
Hãy trích xuất các sự kiện cổ tức/phát hành quyền mua/chào bán từ văn bản sau.
Nếu một bài có nhiều mã cổ phiếu, trả về một mảng JSON, mỗi phần tử là một sự kiện.

Schema mỗi phần tử:
{{
  "ticker": string|null,
  "exchange": string|null,
  "company_name": string|null,
  "event_type": "cash_dividend"|"stock_dividend"|"mixed_dividend"|"rights_issue"|"bonus_share"|"other"|"unknown",
  "event_description": string|null,
  "ex_right_date": "YYYY-MM-DD"|null,
  "record_date": "YYYY-MM-DD"|null,
  "payment_date": "YYYY-MM-DD"|null,
  "cash_dividend_rate": number|null,
  "cash_dividend_per_share": number|null,
  "stock_dividend_rate": number|null,
  "rights_ratio": string|null,
  "issue_price": number|null,
  "raw_evidence": string,
  "confidence": number
}}

Văn bản:
{text}
""".strip()
