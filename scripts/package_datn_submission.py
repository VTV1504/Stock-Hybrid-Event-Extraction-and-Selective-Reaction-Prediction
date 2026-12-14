"""Package the graduation thesis project for submission.

The script copies selected source, data, reports, models, and thesis assets into
a standalone submission folder without deleting or modifying original files.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
BASE_NAME = "DATN_VoThanhVinh_20226074"

EXCLUDED_DIR_NAMES = {
    ".git",
    ".agents",
    ".codex",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ipynb_checkpoints",
    "venv",
    ".venv",
    "node_modules",
    "cache",
}

EXCLUDED_SUFFIXES = {
    ".aux",
    ".log",
    ".out",
    ".toc",
    ".fls",
    ".fdb_latexmk",
    ".synctex.gz",
    ".pyc",
}

REPORT_FILES = [
    "main.pdf",
    "main.tex",
    "references.bib",
    "README.md",
    "QUICK_START.md",
    "COMPLETION_REPORT.md",
]

INPUT_FILES = [
    "data/raw/cafef_articles.jsonl",
    "data/raw/cafef_article_links.csv",
    "data/raw/price_data_real.csv",
    "data/processed/extracted_events_validated.csv",
    "data/processed/extracted_events_validated.jsonl",
    "data/processed/tickers_from_events.csv",
    "data/processed/tickers_from_events.txt",
    "data/processed/event_windows.csv",
    "data/processed/ml_dataset_abnormal_full.csv",
    "data/processed/ml_dataset_abnormal_binary.csv",
    "data/processed/ml_dataset_T7_exright_full.csv",
    "data/processed/ml_dataset_T7_exright_binary.csv",
    "data/processed/ml_dataset_T10_exright_full.csv",
    "data/processed/ml_dataset_T10_exright_binary.csv",
    "data/processed/ml_feature_metadata.json",
]

EXPERIMENT_REPORT_FILES = [
    "reports/four_model_horizon_comparison.md",
    "reports/baseline_model_comparison.csv",
    "reports/baseline_model_comparison.md",
    "reports/baseline_subset_comparison.csv",
    "reports/baseline_subset_comparison.md",
    "reports/t1_exright_model_results.csv",
    "reports/t1_exright_model_results.md",
    "reports/t1_rights_issue_baseline_results.csv",
    "reports/t1_rights_issue_baseline_results.md",
    "reports/t1_t7_model_comparison.csv",
    "reports/t1_t7_experiment_summary.md",
    "reports/t7_exright_model_results.csv",
    "reports/t7_exright_model_results.md",
    "reports/t10_exright_model_results.csv",
    "reports/t10_exright_model_results.md",
    "reports/t10_vs_existing_horizon_comparison.csv",
    "reports/t10_vs_existing_horizon_comparison.md",
    "reports/horizon_split_model_matrix.csv",
    "reports/horizon_split_model_matrix.md",
    "reports/horizon_split_best_models.csv",
    "reports/horizon_split_completeness_matrix.csv",
    "reports/model_metrics.csv",
    "reports/final_evaluation_table.csv",
    "reports/final_evaluation_summary.md",
    "reports/final_high_signal_candidates.csv",
    "reports/final_high_signal_candidates.md",
    "reports/high_signal_zone_results.csv",
    "reports/high_signal_subset_validation.csv",
    "reports/high_signal_subset_validation.md",
    "reports/high_signal_yearly_stability.csv",
    "reports/high_signal_robustness.csv",
    "reports/bearish_pretrend_final_validation.md",
    "reports/event_type_reaction_analysis.csv",
    "reports/event_type_reaction_analysis.md",
    "reports/reaction_analysis_summary.md",
    "reports/reaction_analysis_by_event_type.csv",
    "reports/reaction_analysis_by_market_context.csv",
    "reports/reaction_analysis_by_signal_zone.csv",
    "reports/event_specific_model_results.csv",
    "reports/event_specific_model_results.md",
    "reports/event_specific_feature_importance.csv",
    "reports/event_specific_interpretation.md",
    "reports/feature_distribution_report.md",
    "reports/xgboost_feature_importance.csv",
    "reports/price_data_realism_report.md",
    "reports/dataset_quality_report.md",
    "reports/final_research_findings.md",
    "reports/final_research_interpretation.md",
    "reports/research_signal_analysis.md",
]


def make_submission_root() -> Path:
    """Create the submission root, using a timestamp if the base name exists."""

    target = ROOT / BASE_NAME
    if target.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        target = ROOT / f"{BASE_NAME}_{timestamp}"
    target.mkdir(parents=True, exist_ok=False)
    return target


def should_skip(path: Path) -> bool:
    """Return True for files or directories that should not be copied."""

    if any(part in EXCLUDED_DIR_NAMES for part in path.parts):
        return True
    return path.name in EXCLUDED_DIR_NAMES or path.suffix.lower() in EXCLUDED_SUFFIXES


def copy_file(src: Path, dst: Path, copied: list[Path], missing: list[str]) -> None:
    """Copy a single file if it exists."""

    if not src.exists() or not src.is_file():
        missing.append(str(src.relative_to(ROOT)))
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied.append(dst)


def copy_tree(src: Path, dst: Path, copied: list[Path], missing: list[str]) -> None:
    """Copy a directory tree while excluding caches and build artifacts."""

    if not src.exists() or not src.is_dir():
        missing.append(str(src.relative_to(ROOT)))
        return
    for file_path in src.rglob("*"):
        rel = file_path.relative_to(src)
        if should_skip(rel) or should_skip(file_path.relative_to(ROOT)):
            continue
        if file_path.is_file():
            copy_file(file_path, dst / rel, copied, missing)


def copy_existing_patterns(patterns: Iterable[str], dst_dir: Path, copied: list[Path]) -> list[str]:
    """Copy files matching glob patterns from the project root."""

    missing: list[str] = []
    for pattern in patterns:
        matches = [path for path in ROOT.rglob(pattern) if path.is_file() and not should_skip(path.relative_to(ROOT))]
        if not matches:
            missing.append(pattern)
            continue
        for src in matches:
            copy_file(src, dst_dir / src.relative_to(ROOT), copied, missing)
    return missing


def get_package_version(module_name: str) -> str:
    """Return a package version if importable, otherwise a clear placeholder."""

    try:
        output = subprocess.check_output(
            ["python", "-c", f"import {module_name}; print(getattr({module_name}, '__version__', 'installed'))"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return output.strip()
    except Exception:
        return "not detected"


def write_text(path: Path, content: str) -> None:
    """Write a UTF-8 text file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")


def create_notes(target: Path, missing: list[str]) -> None:
    """Create submission notes required by the submission package."""

    write_text(
        target / "LinkOnline.txt",
        """
Google Drive/OneDrive link: <PASTE_PUBLIC_CLOUD_LINK_HERE>

Note: the cloud folder must be public or explicitly shared with the supervisor and reviewers.
""",
    )

    write_text(
        target / "README_SUBMISSION.md",
        """
# DATN Submission Package

## Thong tin do an

- Ten do an: LLM-Assisted Event-Based Stock Price Reaction Prediction for Vietnamese Corporate Actions
- Sinh vien: Vo Thanh Vinh
- MSSV: 20226074
- Giang vien huong dan: Assoc. Prof. Dr. Cao Tuan Dung

## Mo ta ngan

Day la do an dinh huong nghien cuu ve du doan phan ung gia co phieu theo su kien doanh nghiep tren thi truong chung khoan Viet Nam. He thong gom crawler tin CafeF, rule-based va LLM-assisted event extraction, validation, thu thap gia that tu vnstock va CafeF fallback, xay dung event windows, feature engineering, abnormal-return labeling, XGBoost va cac baseline, selective prediction, reaction analysis va cac bao cao thuc nghiem.

## Cau truc folder

- `report/`: bao cao PDF va source LaTeX.
- `ppt/`: slide thuyet trinh neu co.
- `source code/`: ma nguon pipeline va script tai lap.
- `lib/`: requirements va ghi chu phu thuoc.
- `data/Input/`: du lieu dau vao quan trong cho thuat toan va training.
- `data/Output/`: model, bang ket qua, prediction output, reports va thesis assets.
- `data/Experiment/`: file phuc vu doi chieu va tai lap thuc nghiem.
- `platform/`: thong tin moi truong chay.
- `video/`: video demo neu co.

## Cach chay nhanh nhat

Doc `source code/Note.txt` de cai moi truong va chay lai code. De tai lap ket qua ma khong crawl lai tin, khong goi LLM va khong crawl lai gia, su dung cac file cached trong `data/Input/` va chay cac script training/evaluation trong `source code/scripts/`.

## Doi chieu input/output/experiment

`data/Input/` chua du lieu validated events, event windows, gia that va dataset abnormal-return. `data/Output/` chua models, final reports, tables, charts va thesis assets. `data/Experiment/EXPERIMENT_NOTE.txt` mo ta split, label, neutral zone va file doi chieu voi bang trong thesis.

Day la do an dinh huong nghien cuu, vi vay `data/Input`, `data/Output` va `data/Experiment` la cac thanh phan quan trong nhat de kiem tra va tai lap ket qua.
""",
    )

    write_text(
        target / "source code" / "Note.txt",
        """
Setup and Reproduction Note

Recommended Python version: Python 3.10 or newer.

Create virtual environment:
python -m venv .venv
.venv\\Scripts\\activate

Install dependencies:
pip install -r requirements.txt

Full pipeline command if fresh crawling is required:
python run_pipeline.py --mode full --start-date 2020-01-01 --end-date 2026-05-20 --source cafef --extractor-type llm --llm-policy fallback --price-source vnstock --max-pages 100 --overwrite

Rebuild from cached data without crawling news, calling LLM, or crawling prices:
python scripts/rebuild_windows_features_with_recovered_dates.py --include-recovered high_only --overwrite

Run model experiments from prepared datasets:
python scripts/train_baseline_models.py
python scripts/train_xgboost_models.py
python scripts/train_event_specific_xgboost.py

Important input locations:
- data/Input/extracted_events_validated.csv
- data/Input/event_windows.csv
- data/Input/price_data_real.csv
- data/Input/ml_dataset_abnormal_full.csv
- data/Input/ml_dataset_abnormal_binary.csv

Important output locations:
- data/Output/models/
- data/Output/reports/
- data/Output/outputs/
- data/Output/thesis_assets/

Do not use mock, demo, smoke, or synthetic price data for final results. The final price input is `price_data_real.csv`, where `is_mock_price` is false.

Minimal reproduction order for thesis tables:
1. Use cached files in data/Input.
2. Rebuild event windows/features only if necessary.
3. Train baseline and XGBoost models on the prepared abnormal-return datasets.
4. Compare generated metrics with reports in data/Experiment and data/Output.
""",
    )

    write_text(
        target / "lib" / "LIB_NOTE.txt",
        """
Dependencies are installed with:

pip install -r requirements.txt

System-wide Python packages are not copied into this submission folder. If a package import fails, reinstall from `requirements.txt` in a clean virtual environment.
""",
    )

    write_text(
        target / "data" / "Experiment" / "EXPERIMENT_NOTE.txt",
        """
Experiment Reproduction Note

Final datasets:
- Main full dataset: data/Input/ml_dataset_abnormal_full.csv
- Main binary dataset: data/Input/ml_dataset_abnormal_binary.csv
- Event windows: data/Input/event_windows.csv
- Real prices: data/Input/price_data_real.csv

Split definitions:
- Time split uses earlier observations for training and later observations for testing.
- Stratified random split uses an 80/20 split with label stratification and is reported as a robustness or subset experiment, not as the main chronological generalization claim.

Label definition:
stock_return_h = close[a+h] / close[a] - 1
abnormal_return_h = stock_return_h - market_return_h when market-return data are available.
Binary labels use the abnormal return direction after excluding neutral samples.

Neutral zone:
The experimental setup uses a neutral zone around zero abnormal return to reduce noisy labels. Neutral observations are kept in full datasets but excluded from binary classifier training.

Thesis table mapping:
- four_model_horizon_comparison.md summarizes T+1, T+3, T+7, and T+10 model comparisons.
- baseline_model_comparison.csv and baseline_subset_comparison.csv support baseline comparison tables.
- t1_exright_model_results.csv, t7_exright_model_results.csv, and t10_exright_model_results.csv support horizon-specific result tables.
- final_evaluation_table.csv and final_high_signal_candidates.csv support selective-prediction results.
- thesis_assets/ contains tables and charts prepared for the LaTeX report.
""",
    )

    write_text(
        target / "platform" / "PLATFORM_NOTE.txt",
        f"""
Platform Note

Operating system: {platform.platform()}
Python version: {platform.python_version()}
IDE: Visual Studio Code / local Python environment
LLM runtime: Ollama-compatible local Gemma provider was used for fallback extraction experiments when configured.
vnstock version: {get_package_version("vnstock")}
scikit-learn version: {get_package_version("sklearn")}
XGBoost version: {get_package_version("xgboost")}
LightGBM version: {get_package_version("lightgbm")}

If Overleaf is used for report editing, add the public/private project link in report/Overleaf_Link.txt.
""",
    )

    write_text(
        target / "video" / "VIDEO_NOTE.txt",
        """
Demo video not included yet.

Suggested demo: show the project structure, run an experiment from cached data without crawling or LLM calls, and open generated result tables and thesis assets.
""",
    )

    write_text(
        target / "report" / "Overleaf_Link.txt",
        """
Overleaf link: <PASTE_OVERLEAF_LINK_HERE>

If the thesis is not maintained on Overleaf, this placeholder can be removed before submission.
""",
    )

    if missing:
        write_text(
            target / "MISSING_FILES_AND_TODO.txt",
            "\n".join(
                [
                    "Missing or not detected items:",
                    *[f"- {item}" for item in sorted(set(missing))],
                    "",
                    "User TODO:",
                    "- Paste public cloud link into LinkOnline.txt.",
                    "- Add final presentation slides to ppt/ if available.",
                    "- Add demo video to video/ if available.",
                    "- Add official assignment sheet to report/ if available.",
                    "- Add Overleaf link to report/Overleaf_Link.txt if available.",
                ]
            ),
        )


def directory_tree(path: Path, max_depth: int = 2) -> str:
    """Return a compact directory tree up to max_depth."""

    lines: list[str] = [path.name + "/"]

    def visit(current: Path, prefix: str, depth: int) -> None:
        if depth > max_depth:
            return
        children = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        for index, child in enumerate(children):
            connector = "└── " if index == len(children) - 1 else "├── "
            lines.append(prefix + connector + child.name + ("/" if child.is_dir() else ""))
            if child.is_dir() and depth < max_depth:
                extension = "    " if index == len(children) - 1 else "│   "
                visit(child, prefix + extension, depth + 1)

    visit(path, "", 1)
    return "\n".join(lines)


def main() -> None:
    """Create the DATN submission package."""

    target = make_submission_root()
    copied: list[Path] = []
    missing: list[str] = []

    for subdir in [
        "report",
        "ppt",
        "source code",
        "lib",
        "data/Input",
        "data/Output",
        "data/Experiment",
        "platform",
        "video",
    ]:
        (target / subdir).mkdir(parents=True, exist_ok=True)

    thesis_dir = ROOT / "thesis_report"
    for file_name in REPORT_FILES:
        copy_file(thesis_dir / file_name, target / "report" / file_name, copied, missing)
    for folder_name in ["chapters", "appendices", "figures"]:
        copy_tree(thesis_dir / folder_name, target / "report" / folder_name, copied, missing)

    copy_existing_patterns(["*.ppt", "*.pptx"], target / "ppt", copied)
    copy_existing_patterns(["*.mp4", "*.avi", "*.mov", "*.mkv"], target / "video", copied)
    copy_existing_patterns(["*.docx"], target / "report", copied)

    for item in ["src", "scripts", "configs", "notebooks"]:
        copy_tree(ROOT / item, target / "source code" / item, copied, missing)
    for item in ["run_pipeline.py", "README.md", "requirements.txt", "method_event_based_stock_prediction.txt"]:
        copy_file(ROOT / item, target / "source code" / item, copied, missing)

    copy_file(ROOT / "requirements.txt", target / "lib" / "requirements.txt", copied, missing)
    copy_file(ROOT / "environment.yml", target / "lib" / "environment.yml", copied, missing)

    for rel_path in INPUT_FILES:
        copy_file(ROOT / rel_path, target / "data" / "Input" / Path(rel_path).name, copied, missing)

    copy_tree(ROOT / "models", target / "data" / "Output" / "models", copied, missing)
    copy_tree(ROOT / "outputs", target / "data" / "Output" / "outputs", copied, missing)
    copy_tree(ROOT / "reports" / "thesis_assets", target / "data" / "Output" / "thesis_assets", copied, missing)
    for rel_path in EXPERIMENT_REPORT_FILES:
        copy_file(ROOT / rel_path, target / "data" / "Output" / "reports" / Path(rel_path).name, copied, missing)
        copy_file(ROOT / rel_path, target / "data" / "Experiment" / Path(rel_path).name, copied, missing)
    copy_tree(ROOT / "reports" / "thesis_assets", target / "data" / "Experiment" / "thesis_assets", copied, missing)

    create_notes(target, missing)

    all_files = [path for path in target.rglob("*") if path.is_file()]
    total_size = sum(path.stat().st_size for path in all_files)
    missing_unique = sorted(set(missing))
    summary = [
        directory_tree(target, max_depth=2),
        "",
        f"Total files copied/generated: {len(all_files)}",
        f"Total folder size: {total_size / (1024 * 1024):.2f} MB",
        "",
        "Missing items:",
        *[f"- {item}" for item in missing_unique],
        "",
        "TODO:",
        "- Paste cloud link into LinkOnline.txt.",
        "- Add slides to ppt/ if available.",
        "- Add demo video to video/ if available.",
        "- Add official assignment sheet to report/ if available.",
        "- Add Overleaf link if available.",
    ]
    write_text(target / "PACKAGING_SUMMARY.txt", "\n".join(summary))
    try:
        print("\n".join(summary))
    except UnicodeEncodeError:
        print(("\n".join(summary)).encode("ascii", errors="replace").decode("ascii"))


if __name__ == "__main__":
    main()
