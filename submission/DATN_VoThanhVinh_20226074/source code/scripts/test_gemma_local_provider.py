from __future__ import annotations

import json
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_extractor import build_extraction_prompt, parse_llm_response
from src.llm_providers.gemma_local_provider import GemmaLocalProvider


def main() -> int:
    """Smoke test the local Gemma provider against the configured endpoint."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    provider = GemmaLocalProvider()
    prompt = build_extraction_prompt(
        title="ABC trả cổ tức tiền mặt",
        source_url="smoke-test",
        article_text=(
            "Công ty ABC mã ABC thông báo trả cổ tức bằng tiền mặt tỷ lệ 25%, "
            "cổ đông được nhận 2.500 đồng/cp. Ngày giao dịch không hưởng quyền "
            "10/03/2026, ngày đăng ký cuối cùng 11/03/2026."
        ),
    )

    try:
        raw_response = provider.extract_events(prompt)
        events = parse_llm_response(raw_response)
    except Exception as exc:
        logging.error("Gemma local provider smoke test failed: %s", exc)
        return 1

    print(json.dumps({"events": events}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
