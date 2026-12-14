from __future__ import annotations

import logging
import sys
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_providers.gemma_local_provider import GemmaLocalProvider


def main() -> int:
    """Run a minimal Gemma local provider smoke test."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_dotenv()

    provider = GemmaLocalProvider()
    try:
        raw_result = provider.extract_events('Return only JSON: {"ok": true}')
    except Exception as exc:
        logging.error("Gemma provider test failed: %s", exc)
        return 1

    print(raw_result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
