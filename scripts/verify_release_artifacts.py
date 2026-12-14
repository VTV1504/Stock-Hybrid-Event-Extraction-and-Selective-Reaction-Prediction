"""Verify frozen research inputs and copied artifact hashes without running models."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    """Read a file's SHA-256 without altering its contents."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    """Check the frozen inputs, feature policy and optional handoff manifest."""
    experiment = ROOT / "reports/experiments/revision-v1-clean-20260826-r2"
    manifest = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
    for field in ["input_dataset", "price_dataset"]:
        assert digest(ROOT / manifest[field]) == manifest[field + "_sha256"], field
    assert digest(ROOT / manifest["config_path"]) == manifest["config_sha256"], "config"
    features = manifest["feature_columns"]
    forbidden = re.compile(r"^(?:close_a_plus_|post_return_|stock_return_|abnormal_return_|label_)")
    assert len(features) == 63 and "ticker" not in features
    assert not any(forbidden.match(name) for name in features)
    config = json.loads((ROOT / manifest["config_path"]).read_text())
    assert config["train_end"] == "2023-12-31" and config["final_test_start"] == "2025-01-01"
    assert config["final_test_end"] == "2026-05-20" and config["neutral_zone"] == .01
    copied = ROOT / "release/file_manifest.csv"
    verified = 0
    if copied.exists():
        with copied.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                path = ROOT / row["repository_path"]
                assert path.is_file() and path.stat().st_size == int(row["bytes"]), row["repository_path"]
                assert digest(path) == row["sha256"], row["repository_path"]
                verified += 1
    print(json.dumps({"experiment": manifest["experiment_id"], "frozen_input_hashes": "PASS",
                      "feature_policy": "PASS", "copied_files_verified": verified,
                      "collection_inference_training_performed": False}, indent=2))


if __name__ == "__main__":
    main()
