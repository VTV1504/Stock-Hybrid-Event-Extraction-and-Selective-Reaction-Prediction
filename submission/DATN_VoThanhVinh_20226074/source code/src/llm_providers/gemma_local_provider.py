from __future__ import annotations

import logging
import os
from typing import Any

import requests


LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_ENDPOINT = "http://localhost:11434/api/generate"
DEFAULT_TIMEOUT = 300
RAW_RESPONSE_PREVIEW_CHARS = 300


class GemmaLocalProvider:
    """Ollama-compatible local Gemma provider for event extraction prompts."""

    def __init__(
        self,
        model: str | None = None,
        endpoint: str | None = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.model = model or os.getenv("GEMMA_LOCAL_MODEL", DEFAULT_MODEL)
        self.endpoint = endpoint or os.getenv("GEMMA_LOCAL_ENDPOINT", DEFAULT_ENDPOINT)
        self.timeout = int(os.getenv("GEMMA_LOCAL_TIMEOUT", str(timeout)))

    def extract_events(self, prompt: str) -> str:
        """Call a local Ollama-compatible generate endpoint and return raw text."""

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "top_p": 0.2,
            },
        }
        LOGGER.info(
            "Calling Gemma local provider endpoint=%s model=%s timeout=%s",
            self.endpoint,
            self.model,
            self.timeout,
        )

        try:
            response = requests.post(self.endpoint, json=payload, timeout=self.timeout)
            response.raise_for_status()
        except requests.ConnectionError as exc:
            raise RuntimeError(
                "Gemma local provider connection error: cannot connect to "
                f"{self.endpoint}. Check that Ollama/local server is running and reachable."
            ) from exc
        except requests.Timeout as exc:
            raise RuntimeError(
                "Gemma local provider timeout: request exceeded "
                f"{self.timeout}s for model {self.model} at {self.endpoint}."
            ) from exc
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            raw_preview = preview_response_text(exc.response)
            LOGGER.error(
                "Gemma local provider HTTP error endpoint=%s model=%s timeout=%s status=%s raw=%s",
                self.endpoint,
                self.model,
                self.timeout,
                status_code,
                raw_preview,
            )
            raise RuntimeError(
                "Gemma local provider HTTP error: "
                f"status={status_code}, endpoint={self.endpoint}, raw={raw_preview}"
            ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(
                "Gemma local provider request error: "
                f"{exc.__class__.__name__} at {self.endpoint}: {exc}"
            ) from exc

        LOGGER.info("Gemma local provider HTTP status=%s", response.status_code)

        try:
            data = response.json()
        except ValueError as exc:
            raw_preview = preview_response_text(response)
            LOGGER.error(
                "Gemma local provider JSON decode error endpoint=%s model=%s status=%s raw=%s",
                self.endpoint,
                self.model,
                response.status_code,
                raw_preview,
            )
            raise RuntimeError(
                "Gemma local provider JSONDecodeError: response is not JSON. "
                f"status={response.status_code}, raw={raw_preview}"
            ) from exc

        try:
            raw_text = data["response"]
        except KeyError as exc:
            raw_preview = preview_response_text(response)
            LOGGER.error(
                "Gemma local provider missing response field endpoint=%s model=%s status=%s raw=%s",
                self.endpoint,
                self.model,
                response.status_code,
                raw_preview,
            )
            raise RuntimeError(
                'Gemma local provider KeyError: response JSON missing field "response". '
                f"raw={raw_preview}"
            ) from exc

        if not isinstance(raw_text, str):
            raw_preview = preview_response_text(response)
            raise RuntimeError(
                'Gemma local provider response field "response" is not a string. '
                f"raw={raw_preview}"
            )

        LOGGER.debug("Gemma local provider returned %s characters", len(raw_text))
        return raw_text


def preview_response_text(response: requests.Response | None) -> str:
    """Return a short response text preview for logging and errors."""

    if response is None:
        return ""
    return response.text[:RAW_RESPONSE_PREVIEW_CHARS].replace("\n", "\\n")
