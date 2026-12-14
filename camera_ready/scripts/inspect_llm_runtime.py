"""Inspect local model availability without generating text or changing models."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv


def main() -> None:
    """Request only Ollama's read-only model list on the configured loopback host."""
    root = Path(__file__).resolve().parents[2]
    load_dotenv(root / ".env")
    endpoint = urlsplit(os.getenv("GEMMA_LOCAL_ENDPOINT", "http://127.0.0.1:11434/api/generate"))
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "inference_calls": 0,
              "configured_model": os.getenv("GEMMA_LOCAL_MODEL", ""), "status": "not_checked"}
    if endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
        record["status"] = "not_checked_nonlocal_endpoint"
    else:
        url = f"{endpoint.scheme}://{endpoint.netloc}/api/tags"
        record["metadata_endpoint"] = url
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(url, timeout=3)
                response.raise_for_status()
                record["models"] = [{key: item.get(key) for key in ["name", "digest", "size"]}
                                    for item in response.json().get("models", [])]
                record["status"] = "metadata_available"
        except (requests.RequestException, ValueError) as error:
            record["status"] = "metadata_unavailable"
            record["error"] = str(error)
    (root / "camera_ready/audit/llm_runtime_probe.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
