"""Audit, classify, and archive obsolete project files without deleting them."""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = ROOT / "archive"
REPORT_DIR = ROOT / "reports"

FINAL_KEYWORDS = (
    "ml_dataset_abnormal",
    "event_specific",
    "event_type_reaction",
    "reaction_analysis",
    "final_",
    "high_signal",
    "thesis_assets",
    "xgboost_abnormal",
    "price_data_real",
    "price_data.csv",
    "extracted_events_validated",
    "event_windows.csv",
    "tickers_from_events",
)
ARCHIVE_NAME_KEYWORDS = ("smoke", "demo", "sample", "toy", "mock", "dummy", "synthetic", "fake")
DEBUG_REPORT_KEYWORDS = ("debug", "failed", "failure_reasons", "failed_examples")
DELETE_CANDIDATE_KEYWORDS = (".tmp", ".temp", ".bak", ".old")


@dataclass
class FileRecord:
    path: Path
    size: int
    modified: str
    category: str
    status: str
    reason: str
    archive_target: str = ""


def main() -> None:
    """Run the cleanup workflow."""

    REPORT_DIR.mkdir(exist_ok=True)
    ensure_archive_dirs()
    records = audit_project()
    write_audit(records)
    archive_records = [record for record in records if record.status == "ARCHIVE"]
    move_archive_files(archive_records)
    write_structure_report()
    write_thesis_safe_files(records)
    write_delete_candidates(records)
    write_summary(records)
    print_counts(records)


def audit_project() -> list[FileRecord]:
    """Scan and classify project files."""

    records: list[FileRecord] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if should_skip(rel):
            continue
        stat = path.stat()
        status, reason = classify_file(path)
        records.append(
            FileRecord(
                path=rel,
                size=stat.st_size,
                modified=datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                category=category_for(rel),
                status=status,
                reason=reason,
            )
        )
    return records


def should_skip(rel: Path) -> bool:
    """Skip git internals and already archived files."""

    parts = rel.parts
    return (
        not parts
        or parts[0] in {".git", "archive"}
        or "__pycache__" in parts
        or rel.name.endswith(".pyc")
    )


def classify_file(path: Path) -> tuple[str, str]:
    """Classify a file as FINAL, ARCHIVE, DELETE_CANDIDATE, or UNKNOWN."""

    rel = path.relative_to(ROOT)
    rel_text = str(rel).replace("\\", "/").lower()
    name = rel.name.lower()

    if rel_text.startswith(("venv/", ".venv/", "env/")):
        return "DELETE_CANDIDATE", "local virtual environment; review before deletion"
    if rel_text.startswith("configs/"):
        return "FINAL", "pipeline configuration retained"
    if is_cleanup_report(rel):
        return "FINAL", "cleanup report or cleanup script"
    if rel_text.startswith("reports/thesis_assets/"):
        return "FINAL", "thesis asset"
    if rel_text.startswith("src/"):
        return "FINAL", "source code retained"
    if rel_text in {"run_pipeline.py", "requirements.txt", "readme.md", "method_event_based_stock_prediction.txt"}:
        return "FINAL", "final repository file"
    if rel_text.startswith("models/"):
        if "xgboost" in name:
            return "FINAL", "final XGBoost model"
        return "ARCHIVE", "non-final baseline or old model"
    if rel_text.startswith("scripts/"):
        if any(keyword in name for keyword in ARCHIVE_NAME_KEYWORDS):
            return "ARCHIVE", "script name indicates smoke/demo/sample/toy/mock"
        return "FINAL", "script retained for reproducibility"
    if rel_text.startswith("outputs/"):
        if any(keyword in name for keyword in ARCHIVE_NAME_KEYWORDS):
            return "ARCHIVE", "sample/demo output"
        return "UNKNOWN", "output file not clearly final"
    if rel_text.startswith("data/cache/") or rel_text.startswith("cache/"):
        return "DELETE_CANDIDATE", "cache file; review before deletion"
    if rel_text.startswith("logs/"):
        return "ARCHIVE", "log file archived"
    if any(keyword in name for keyword in DELETE_CANDIDATE_KEYWORDS):
        return "DELETE_CANDIDATE", "temporary/backup filename"
    if any(keyword in rel_text for keyword in ARCHIVE_NAME_KEYWORDS):
        return "ARCHIVE", "name contains demo/mock/sample/toy keyword"
    if rel_text.startswith("reports/") and any(keyword in name for keyword in DEBUG_REPORT_KEYWORDS):
        return "ARCHIVE", "old debug/failure report"
    if rel_text.startswith("reports/"):
        if any(keyword in rel_text for keyword in FINAL_KEYWORDS):
            return "FINAL", "final report family"
        if name in {
            "model_metrics.csv",
            "xgboost_feature_importance.csv",
            "feature_importance_by_event_type.csv",
            "walk_forward_results.csv",
            "threshold_optimization.csv",
            "ablation_study.csv",
            "price_data_realism_report.md",
            "dataset_quality_report.md",
            "feature_distribution_report.md",
        }:
            return "FINAL", "final experiment report"
        return "ARCHIVE", "report not in final allow-list"
    if rel_text.startswith("data/"):
        return classify_dataset(path, rel_text)
    if rel.suffix.lower() in {".tmp", ".temp", ".bak"}:
        return "DELETE_CANDIDATE", "temporary file"
    return "UNKNOWN", "manual review required"


def classify_dataset(path: Path, rel_text: str) -> tuple[str, str]:
    """Classify datasets conservatively using names and basic content checks."""

    name = path.name.lower()
    if any(keyword in rel_text for keyword in ARCHIVE_NAME_KEYWORDS):
        return "ARCHIVE", "dataset name indicates demo/mock/sample/toy"
    if any(keyword in rel_text for keyword in FINAL_KEYWORDS):
        return "FINAL", "final dataset family"
    if name in {"cafef_articles.jsonl", "cafef_article_links.csv", "price_data.csv", "price_data_real.csv"}:
        return "FINAL", "final raw input or real price data"
    if name in {
        "extracted_events_rule_based.csv",
        "ml_dataset.csv",
        "ml_dataset_full.csv",
        "ml_dataset_binary.csv",
        "ml_dataset_multi_horizon.csv",
        "ml_feature_metadata.json",
    }:
        return "ARCHIVE", "superseded by final abnormal-return datasets and metadata"
    if name.endswith(".csv") and ("ml_dataset" in name or "event_windows" in name):
        rows = count_csv_rows(path)
        if rows < 500:
            return "ARCHIVE", f"early dataset below 500 rows ({rows})"
    if name.endswith(".csv") and has_single_class_label(path):
        return "ARCHIVE", "single-class label dataset"
    if name in {
        "extracted_events_rule_based.jsonl",
        "extracted_events_rule_first.jsonl",
        "extracted_events_llm_raw.jsonl",
        "price_data.jsonl",
    }:
        return "ARCHIVE", "intermediate or superseded dataset"
    return "UNKNOWN", "dataset not clearly final"


def count_csv_rows(path: Path) -> int:
    """Count CSV data rows without loading the full file."""

    try:
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as file:
            return max(sum(1 for _ in file) - 1, 0)
    except OSError:
        return 0


def has_single_class_label(path: Path) -> bool:
    """Detect one-class label CSVs."""

    try:
        df = pd.read_csv(path, nrows=5000)
    except Exception:
        return False
    for column in df.columns:
        if column.startswith("label") or "label_" in column:
            values = df[column].dropna().astype(str).unique()
            if len(values) == 1 and values[0] in {"0", "1", "0.0", "1.0"}:
                return True
    return False


def category_for(rel: Path) -> str:
    """Return high-level project category."""

    first = rel.parts[0] if rel.parts else ""
    if first == "src":
        return "Source code files"
    if first == "data":
        return "Datasets"
    if first == "reports":
        return "Reports"
    if first == "models":
        return "Models"
    if first == "logs":
        return "Logs"
    if first in {"outputs", "cache"}:
        return "Temporary outputs"
    if first == "scripts":
        return "Source code files"
    return "Temporary outputs"


def is_cleanup_report(rel: Path) -> bool:
    """Keep cleanup reports/scripts as final."""

    name = rel.name.lower()
    return name.startswith("project_cleanup") or name in {
        "project_structure_after_cleanup.md",
        "thesis_safe_files.md",
        "delete_candidates.md",
    } or str(rel).replace("\\", "/") == "scripts/project_cleanup.py"


def ensure_archive_dirs() -> None:
    """Create archive subdirectories."""

    for folder in ["mock_data", "demo_outputs", "old_reports", "old_datasets", "old_models", "temp"]:
        (ARCHIVE_DIR / folder).mkdir(parents=True, exist_ok=True)


def move_archive_files(records: Iterable[FileRecord]) -> None:
    """Move ARCHIVE files into archive while preserving their relative paths."""

    for record in records:
        src = ROOT / record.path
        if not src.exists():
            continue
        target_root = archive_bucket(record)
        dst = unique_path(target_root / record.path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        record.archive_target = str(dst.relative_to(ROOT))


def archive_bucket(record: FileRecord) -> Path:
    """Choose archive bucket for a file."""

    rel_text = str(record.path).replace("\\", "/").lower()
    if "mock" in rel_text or "dummy" in rel_text or "synthetic" in rel_text or "fake" in rel_text:
        return ARCHIVE_DIR / "mock_data"
    if "demo" in rel_text or "smoke" in rel_text or "sample" in rel_text or "toy" in rel_text:
        return ARCHIVE_DIR / "demo_outputs"
    if record.category == "Reports":
        return ARCHIVE_DIR / "old_reports"
    if record.category == "Datasets":
        return ARCHIVE_DIR / "old_datasets"
    if record.category == "Models":
        return ARCHIVE_DIR / "old_models"
    return ARCHIVE_DIR / "temp"


def unique_path(path: Path) -> Path:
    """Avoid overwriting archive files."""

    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    idx = 1
    while True:
        candidate = parent / f"{stem}_{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def write_audit(records: list[FileRecord]) -> None:
    """Write project cleanup audit."""

    lines = ["# Project Cleanup Audit", "", "Generated before archive moves.", ""]
    for category in [
        "Source code files",
        "Datasets",
        "Reports",
        "Models",
        "Temporary outputs",
        "Logs",
    ]:
        subset = [record for record in records if record.category == category]
        lines.extend([f"## {category}", "", markdown_table(records_to_rows(subset)), ""])
    (REPORT_DIR / "project_cleanup_audit.md").write_text("\n".join(lines), encoding="utf-8")


def write_structure_report() -> None:
    """Write final project tree after archive moves."""

    roots = ["src", "data", "models", "reports", "archive", "docs"]
    lines = ["# Project Structure After Cleanup", ""]
    for root in roots:
        path = ROOT / root
        lines.append(f"## {root}/")
        if not path.exists():
            lines.append("- not available")
            lines.append("")
            continue
        for child in sorted(path.rglob("*")):
            if child.is_dir():
                continue
            rel = child.relative_to(ROOT)
            rel_text = str(rel).replace("\\", "/")
            if "__pycache__" in rel.parts or rel.name.endswith(".pyc") or rel_text.startswith("data/cache/"):
                continue
            depth = len(rel.parts) - 1
            if depth > 3:
                continue
            lines.append(f"- {rel}")
        lines.append("")
    (REPORT_DIR / "project_structure_after_cleanup.md").write_text("\n".join(lines), encoding="utf-8")


def write_thesis_safe_files(records: list[FileRecord]) -> None:
    """Write list of files approved for thesis use."""

    approved = []
    for record in records:
        if record.status != "FINAL":
            continue
        rel_text = str(record.path).replace("\\", "/")
        if rel_text.startswith(("data/", "reports/thesis_assets/", "reports/final", "reports/event_", "reports/high_signal", "reports/reaction", "reports/model_metrics", "models/xgboost")):
            approved.append(record)
    lines = ["# Thesis Safe Files", "", "FILES APPROVED FOR THESIS", "", markdown_table(records_to_rows(approved))]
    (REPORT_DIR / "thesis_safe_files.md").write_text("\n".join(lines), encoding="utf-8")


def write_delete_candidates(records: list[FileRecord]) -> None:
    """Write delete-candidate plan without deleting files."""

    candidates = [record for record in records if record.status == "DELETE_CANDIDATE"]
    lines = ["# Delete Candidates", "", "No files were deleted. Review manually before deletion.", "", markdown_table(records_to_rows(candidates))]
    (REPORT_DIR / "delete_candidates.md").write_text("\n".join(lines), encoding="utf-8")


def write_summary(records: list[FileRecord]) -> None:
    """Write cleanup summary."""

    counts = {status: sum(1 for record in records if record.status == status) for status in ["FINAL", "ARCHIVE", "DELETE_CANDIDATE", "UNKNOWN"]}
    archived = [record for record in records if record.status == "ARCHIVE"]
    archived_inventory = archive_inventory_rows()
    lines = [
        "# Project Cleanup Summary",
        "",
        "No files were deleted. Files classified as ARCHIVE were moved into archive/ subdirectories.",
        "",
        "## Counts",
        "",
    ]
    lines.extend([f"- {key}: {value}" for key, value in counts.items()])
    lines.extend(["", "## Archived Files", "", markdown_table(records_to_rows(archived, include_archive=True))])
    lines.extend(["", f"## Existing Archive Inventory ({len(archived_inventory)} files)", "", markdown_table(archived_inventory)])
    lines.extend(["", "## Unknown Files", "", markdown_table(records_to_rows([record for record in records if record.status == "UNKNOWN"]))])
    (REPORT_DIR / "project_cleanup_summary.md").write_text("\n".join(lines), encoding="utf-8")


def print_counts(records: list[FileRecord]) -> None:
    """Print final counts."""

    for status in ["FINAL", "ARCHIVE", "DELETE_CANDIDATE", "UNKNOWN"]:
        print(f"{status}={sum(1 for record in records if record.status == status)}")
    print(f"ARCHIVED_IN_ARCHIVE={len(archive_inventory_rows())}")
    print(f"archive_dir={ARCHIVE_DIR}")
    print("reports=project_cleanup_audit.md, project_cleanup_summary.md, project_structure_after_cleanup.md, thesis_safe_files.md, delete_candidates.md")


def archive_inventory_rows() -> list[dict[str, object]]:
    """Return current archive inventory rows."""

    rows: list[dict[str, object]] = []
    if not ARCHIVE_DIR.exists():
        return rows
    for path in sorted(ARCHIVE_DIR.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        rows.append(
            {
                "path": str(path.relative_to(ROOT)),
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            }
        )
    return rows


def records_to_rows(records: list[FileRecord], include_archive: bool = False) -> list[dict[str, object]]:
    """Convert records to table rows."""

    rows = []
    for record in records:
        row: dict[str, object] = {
            "path": str(record.path),
            "size": record.size,
            "modified": record.modified,
            "category": record.category,
            "suspected_status": record.status,
            "reason": record.reason,
        }
        if include_archive:
            row["archive_target"] = record.archive_target
        rows.append(row)
    return rows


def markdown_table(rows: list[dict[str, object]]) -> str:
    """Render rows as markdown table."""

    if not rows:
        return "_No rows_"
    headers = list(rows[0].keys())
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")).replace("\n", " ") for header in headers) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
