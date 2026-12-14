from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

from src.llm_extractor import LLMProvider, UnconfiguredLLMProvider
from src.llm_providers.gemma_local_provider import GemmaLocalProvider


LOGGER = logging.getLogger(__name__)


def get_llm_provider() -> LLMProvider:
    """Return the configured LLM provider, or an unconfigured fallback provider."""

    load_dotenv()
    provider_name = os.getenv("LLM_PROVIDER", "").strip().lower()

    if provider_name == "gemma_local":
        LOGGER.info("Using local Gemma LLM provider")
        return GemmaLocalProvider()

    if provider_name:
        LOGGER.warning("Unknown LLM_PROVIDER=%s. Falling back to unconfigured provider.", provider_name)
    return UnconfiguredLLMProvider()
