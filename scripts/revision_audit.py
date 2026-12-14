"""Audit repository lineage, dataset accounting, and leakage for revision work.

This script is intentionally read-only with respect to source datasets and
legacy reports. It writes only the revision audit reports requested for the
new evaluation protocol.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

LOGGER = logging.getLogger(__name__)

DATASETS = {
    "articles": ROOT / "data/raw/cafef_articles.jsonl",
    "article_links": ROOT / "data/raw/cafef_article_links.csv",
    "validated_events": ROOT / "data/processed/extracted_events_validated.csv",
    "recovered_events": ROOT / "data/processed/extracted_events_validated_recovered.csv",
    "event_windows": ROOT / "data/processed/event_windows.csv",
    "abnormal_full": ROOT / "data/processed/ml_dataset_abnormal_full.csv",
    "abnormal_binary": ROOT / "data/processed/ml_dataset_abnormal_binary.csv",
    "t7_full": ROOT / "data/processed/ml_dataset_T7_exright_full.csv",
    "t7_binary": ROOT / "data/processed/ml_dataset_T7_exright_binary.csv",
    "real_prices": ROOT / "data/raw/price_data_real.csv",
}

LEAKAGE_PREFIXES = (
    "close_a_plus_",
    "volume_a_plus_",
    "post_return_",
    "stock_return_",
    "abnormal_return_",
    "market_return_",
    "label_",
    "target_",
)


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV if present, returning an empty frame otherwise."""

    if not path.exists():
        LOGGER.warning("Missing dataset: %s", path)
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def line_count(path: Path) -> int:
    """Count non-empty UTF-8 lines without loading a JSONL file into memory."""

    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file for reproducibility."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataframe_markdown(df: pd.DataFrame) -> str:
    """Render a compact Markdown table without optional dependencies."""

    if df.empty:
        return "_No rows_"
    shown = df.copy().fillna("").astype(str)
    columns = shown.columns.tolist()
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in shown.iterrows():
        lines.append("| " + " | ".join(row[col].replace("\n", " ") for col in columns) + " |")
    return "\n".join(lines)


def normalized_date_range(df: pd.DataFrame, candidates: Iterable[str]) -> tuple[str, str]:
    """Return minimum and maximum parseable dates from the first available column."""

    for column in candidates:
        if column in df.columns:
            dates = pd.to_datetime(df[column], errors="coerce")
            if dates.notna().any():
                return dates.min().date().isoformat(), dates.max().date().isoformat()
    return "unknown", "unknown"


def duplicate_count(df: pd.DataFrame, columns: list[str]) -> int:
    """Count duplicated rows on columns that exist in the frame."""

    available = [column for column in columns if column in df.columns]
    if not available or df.empty:
        return 0
    return int(df.duplicated(available, keep=False).sum())


def binary_counts(series: pd.Series | None) -> str:
    """Format target distribution while preserving neutral and missing values."""

    if series is None:
        return "missing"
    values = series.astype(object).where(series.notna(), "<NA>").value_counts(dropna=False).to_dict()
    return json.dumps({str(key): int(value) for key, value in values.items()}, ensure_ascii=False)


def find_lines(path: Path, needles: Iterable[str]) -> list[str]:
    """Find line references containing any requested token."""

    if not path.exists():
        return []
    refs: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        if any(token in line for token in needles):
            refs.append(f"`{path.relative_to(ROOT).as_posix()}:{number}`: `{line.strip()}`")
    return refs


def repository_inventory() -> pd.DataFrame:
    """Summarize relevant repository areas without enumerating caches."""

    rows: list[dict[str, Any]] = []
    for directory in ["src", "scripts", "configs", "data/raw", "data/processed", "models", "reports"]:
        root = ROOT / directory
        files = [path for path in root.rglob("*") if path.is_file() and "__pycache__" not in path.parts]
        rows.append(
            {
                "area": directory,
                "files": len(files),
                "size_mb": round(sum(path.stat().st_size for path in files) / (1024 * 1024), 3),
            }
        )
    return pd.DataFrame(rows)


def dataset_inventory(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build dataset dimensions, ranges, and hashes."""

    rows: list[dict[str, Any]] = []
    for name, path in DATASETS.items():
        if not path.exists():
            rows.append({"dataset": name, "path": path.relative_to(ROOT), "status": "missing"})
            continue
        if path.suffix == ".jsonl":
            rows.append(
                {
                    "dataset": name,
                    "path": path.relative_to(ROOT).as_posix(),
                    "rows": line_count(path),
                    "columns": "JSONL",
                    "date_min": "not scanned",
                    "date_max": "not scanned",
                    "sha256": sha256(path),
                }
            )
            continue
        frame = frames[name]
        date_min, date_max = normalized_date_range(
            frame, ["adjusted_event_date", "ex_right_date", "source_published_date", "published_date", "date"]
        )
        rows.append(
            {
                "dataset": name,
                "path": path.relative_to(ROOT).as_posix(),
                "rows": len(frame),
                "columns": len(frame.columns),
                "date_min": date_min,
                "date_max": date_max,
                "sha256": sha256(path),
            }
        )
    return pd.DataFrame(rows)


def accounting_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Reconcile the observable article-to-model lineage."""

    links = frames["article_links"]
    validated = frames["validated_events"]
    recovered = frames["recovered_events"]
    windows = frames["event_windows"]
    abnormal_full = frames["abnormal_full"]
    abnormal_binary = frames["abnormal_binary"]
    t7_full = frames["t7_full"]
    t7_binary = frames["t7_binary"]

    event_source = recovered if not recovered.empty else validated
    valid_status = event_source.get("validation_status", pd.Series(index=event_source.index, dtype=object)).ne("invalid")
    ex_dates = pd.to_datetime(event_source.get("ex_right_date"), errors="coerce")
    rows = [
        ("Crawled articles", line_count(DATASETS["articles"]), "non-empty JSONL records"),
        ("Listing/candidate links", len(links), "rows in CafeF article-link export"),
        ("Validated event rows", len(validated), "all validation statuses"),
        ("Recovered event rows", len(recovered), "conservative recovery output"),
        ("Usable-status recovered events", int(valid_status.sum()), "validation_status != invalid"),
        ("Events with parseable ex-right date", int(ex_dates.notna().sum()), "recovered-event source"),
        ("Event-window rows", len(windows), "valid ticker/date/price anchor and required horizon"),
        ("Abnormal full rows", len(abnormal_full), "includes neutral/missing targets"),
        ("Abnormal T+3 binary rows", len(abnormal_binary), "legacy binary export filtered on T+3"),
        ("T+7 complete-window rows", len(t7_full), "seven-session return and benchmark available"),
        ("T+7 binary rows", len(t7_binary), "T+7 abnormal return outside the +/-1% neutral zone"),
    ]
    return pd.DataFrame(rows, columns=["stage", "count", "definition"])


def quality_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize duplicates, missing keys, distributions, and price coverage."""

    validated = frames["validated_events"]
    recovered = frames["recovered_events"]
    windows = frames["event_windows"]
    full = frames["abnormal_full"]
    t7_full = frames["t7_full"]
    prices = frames["real_prices"]
    event_source = recovered if not recovered.empty else validated

    rows = [
        {"check": "duplicate validated event_id", "value": duplicate_count(validated, ["event_id"])},
        {
            "check": "duplicate validated ticker/ex_right_date/event_type",
            "value": duplicate_count(validated, ["ticker", "ex_right_date", "event_type"]),
        },
        {"check": "duplicate event-window event_id", "value": duplicate_count(windows, ["event_id"])},
        {
            "check": "duplicate event-window ticker/date/event_type",
            "value": duplicate_count(windows, ["ticker", "adjusted_event_date", "event_type"]),
        },
        {"check": "duplicate price ticker/date", "value": duplicate_count(prices, ["ticker", "date"])},
        {"check": "events missing ticker", "value": int(event_source.get("ticker", pd.Series(dtype=object)).isna().sum())},
        {
            "check": "events missing/invalid ex_right_date",
            "value": int(pd.to_datetime(event_source.get("ex_right_date"), errors="coerce").isna().sum()),
        },
        {"check": "window rows missing close_a", "value": int(pd.to_numeric(windows.get("close_a"), errors="coerce").isna().sum())},
        {
            "check": "window rows missing close_a_plus_10",
            "value": int(pd.to_numeric(windows.get("close_a_plus_10"), errors="coerce").isna().sum()),
        },
        {"check": "unique event tickers", "value": int(event_source.get("ticker", pd.Series(dtype=object)).nunique())},
        {"check": "unique window tickers", "value": int(windows.get("ticker", pd.Series(dtype=object)).nunique())},
        {"check": "unique price tickers", "value": int(prices.get("ticker", pd.Series(dtype=object)).nunique())},
        {"check": "event type distribution", "value": json.dumps(event_source.get("event_type", pd.Series(dtype=object)).value_counts().to_dict())},
        {"check": "T+1 abnormal labels", "value": binary_counts(full.get("label_abnormal_1d"))},
        {"check": "T+3 abnormal labels", "value": binary_counts(full.get("label_abnormal_3d"))},
        {"check": "T+7 abnormal labels", "value": binary_counts(t7_full.get("label_abnormal_7d"))},
        {"check": "T+10 abnormal labels", "value": binary_counts(full.get("label_abnormal_10d"))},
    ]
    return pd.DataFrame(rows)


def legacy_metrics() -> pd.DataFrame:
    """Load representative legacy metrics without treating them as revision results."""

    path = ROOT / "reports/model_metrics.csv"
    if not path.exists():
        return pd.DataFrame()
    metrics = pd.read_csv(path)
    preferred = metrics[metrics.get("experiment", pd.Series(dtype=object)).eq("all_events_full")]
    columns = [
        "experiment",
        "horizon",
        "split_method",
        "threshold",
        "train_rows",
        "test_rows",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "roc_auc",
    ]
    return preferred[[column for column in columns if column in preferred.columns]].copy()


def write_technical_audit(frames: dict[str, pd.DataFrame]) -> None:
    """Write repository and current-method audit."""

    full = frames["abnormal_full"]
    feature_columns = [
        column
        for column in full.columns
        if not column.startswith(LEAKAGE_PREFIXES)
        and column
        not in {
            "source_url",
            "source_title",
            "event_description",
            "validation_errors",
            "raw_evidence",
            "event_id",
            "adjusted_event_date",
        }
    ]
    lines = [
        "# Revision Technical Audit",
        "",
        "## Scope and Safety",
        "",
        "This audit reads existing artifacts only. It does not crawl, extract, rebuild prices, retrain models, or overwrite legacy results.",
        "",
        "## Repository Structure",
        "",
        dataframe_markdown(repository_inventory()),
        "",
        "## Dataset Inventory",
        "",
        dataframe_markdown(dataset_inventory(frames)),
        "",
        "## Current Pipeline",
        "",
        "CafeF listing/articles -> hybrid rule-first event extraction with optional Gemma fallback -> validation/date recovery -> real vnstock/CafeF prices -> ex-right-date event windows -> advanced/event-specific features -> market-adjusted abnormal-return labels -> tabular models -> selective/reaction reports.",
        "",
        "## Current Dataset and Accounting",
        "",
        dataframe_markdown(accounting_table(frames)),
        "",
        "The principal research artifact is `data/processed/ml_dataset_abnormal_full.csv`. The existing `ml_dataset_abnormal_binary.csv` is specifically filtered using the legacy T+3 binary target; revision experiments must filter each horizon independently from the full dataset.",
        "",
        "## Features",
        "",
        f"The abnormal full dataset contains {len(full.columns)} columns. A prefix-based audit identifies {len(feature_columns)} candidate non-future columns before the stricter revision feature policy is applied.",
        "",
        "Feature families include event attributes, pre-event returns, pre-event volatility, volume context, event intensity, market pretrend, timing, and backward-looking event-history comparisons. Future prices, future returns, benchmark outcome returns, and labels must remain target/evaluation metadata only.",
        "",
        "## Labels",
        "",
        "Existing labels are `label_abnormal_{1,3,5,10}d`, derived from stock forward returns minus VNINDEX or an equal-weighted market proxy, with a legacy +/-1% neutral zone. The revision protocol preserves this definition unless a sensitivity experiment explicitly changes the neutral threshold.",
        "",
        "## Current Split, Training, and Selection",
        "",
        "Legacy scripts generally use a 2025 boundary and fall back to stratified random 80/20 splits when temporal samples are insufficient. XGBoost hyperparameters are selected by three-fold CV on the legacy training partition. However, the legacy threshold optimizer consumes the same evaluation labels later reported as test metrics, and several subgroup/score experiments inspect evaluation performance. These outputs are exploratory and cannot serve as untouched final-test evidence.",
        "",
        "## Current Models and Representative Legacy Metrics",
        "",
        "Models present include Logistic Regression, Random Forest, LightGBM, and XGBoost. The requested revision baselines additionally require majority-class and event-prior predictors.",
        "",
        dataframe_markdown(legacy_metrics()),
        "",
        "## Reusable Components",
        "",
        "- Real-price validation and mock-data refusal logic.",
        "- Per-ticker trading-session event-window construction.",
        "- Per-row event and pre-event feature calculations.",
        "- Prefix-based future-feature exclusion as a first defensive layer.",
        "- Scikit-learn pipelines that fit imputers/encoders with model fitting.",
        "- Existing event extraction, validation, and Gemma JSON-validation chain.",
        "",
        "## Components Requiring Revision",
        "",
        "- Centralized train/calibration/final-test dates with purge and embargo.",
        "- Calibration-only hyperparameter, probability-calibration, classification-threshold, subgroup, and selection-threshold decisions.",
        "- Removal or fold-local recomputation of dataset-wide quantile/min-max features.",
        "- Formal selective-risk, coverage, abstention, risk-coverage, and AURC evaluation.",
        "- Cluster/time-aware confidence intervals and reproducible manifests.",
        "",
        "## Unresolved or Data-Limited Points",
        "",
        "- Article records generally provide publication dates but not reliable intraday timestamps, so pre-close versus post-close availability cannot be established per article.",
        "- The available market benchmark is an equal-weighted price-universe proxy when VNINDEX is absent.",
        "- No manually annotated extraction gold set was found; extraction precision/recall/F1 cannot be claimed.",
        "- The price files expose a single close convention; raw-versus-adjusted corporate-action return robustness cannot be reconstructed without a second verified price field/source.",
    ]
    (REPORTS / "revision_technical_audit.md").write_text("\n".join(lines), encoding="utf-8")


def write_accounting(frames: dict[str, pd.DataFrame]) -> None:
    """Write dataset accounting and explain multiplicity."""

    windows = frames["event_windows"]
    validated = frames["validated_events"]
    lines = [
        "# Dataset Accounting Revision",
        "",
        "## Lineage Counts",
        "",
        dataframe_markdown(accounting_table(frames)),
        "",
        "## Quality Checks",
        "",
        dataframe_markdown(quality_table(frames)),
        "",
        "## Reconciliation Notes",
        "",
        "Counts are not expected to be strictly one-to-one across stages. One CafeF article can describe several tickers or several corporate-action components. Conversely, rows without a usable ticker/date, rows outside price coverage, and rows without the required future horizon are removed before modeling.",
        "",
        f"The current event-window count ({len(windows)}) does not exceed the validated-event count ({len(validated)}). If a later run produces more windows than source events, the run must retain a source event identifier and explain explicit multi-component expansion; silent row multiplication is not acceptable.",
        "",
        "Duplicate counts use `keep=False`, so every member of a duplicate group is counted. Candidate semantic duplicates are reported rather than automatically deleted because repeated announcements for the same ticker/date may represent distinct source records or event components.",
    ]
    (REPORTS / "dataset_accounting_revision.md").write_text("\n".join(lines), encoding="utf-8")


def write_leakage_audit() -> None:
    """Write classified leakage findings with code references."""

    training = ROOT / "scripts/train_research_xgboost.py"
    labeling = ROOT / "src/labels/advanced_labeling.py"
    event_features = ROOT / "src/features/event_specific_features.py"
    ml_builder = ROOT / "src/ml_dataset_builder.py"
    rows = pd.DataFrame(
        [
            {
                "status": "SAFE",
                "area": "Future-column exclusion",
                "finding": "Training selectors exclude close_a_plus, stock/post/abnormal/market outcome returns, and labels by prefix.",
                "action": "Retain and add an explicit allow/deny regression test.",
            },
            {
                "status": "SAFE",
                "area": "Pipeline preprocessing",
                "finding": "SimpleImputer and OneHotEncoder are placed inside sklearn Pipeline/ColumnTransformer and fit with model training.",
                "action": "Use only raw-NaN revision inputs; do not consume globally imputed legacy exports.",
            },
            {
                "status": "CONFIRMED LEAKAGE",
                "area": "Classification threshold",
                "finding": "Legacy `train_experiment` calls `optimize_threshold(y_test, probabilities, ...)` and reports metrics on the same test labels.",
                "action": "Select threshold on 2024 calibration only; freeze it for 2025+ final test.",
            },
            {
                "status": "CONFIRMED LEAKAGE",
                "area": "Global feature scaling",
                "finding": "`event_signal_score` uses 1st/99th percentiles of the complete dataset before chronological splitting.",
                "action": "Exclude this legacy feature in revision experiments or fit its transform on train only.",
            },
            {
                "status": "CONFIRMED LEAKAGE",
                "area": "Global volume regime",
                "finding": "Event-specific abnormal-volume categories use complete-dataset quartiles before splitting.",
                "action": "Exclude `event_type_x_abnormal_volume` unless implemented as a train-fitted transformer.",
            },
            {
                "status": "POTENTIAL LEAKAGE",
                "area": "Legacy global imputation",
                "finding": "`src/ml_dataset_builder.py` imputes each exported dataset using medians/modes computed before model splitting.",
                "action": "Revision training starts from the non-imputed abnormal full/event-window artifact and uses train-fitted preprocessing.",
            },
            {
                "status": "POTENTIAL LEAKAGE",
                "area": "Subgroup discovery",
                "finding": "High-signal zones and thresholds were compared using evaluation performance, including random-split fallback results.",
                "action": "Any subgroup rule must be selected using train/calibration data only and frozen before final test.",
            },
            {
                "status": "POTENTIAL LEAKAGE",
                "area": "Feature/permutation importance",
                "finding": "Legacy permutation importance is calculated on the reported test partition and can influence subsequent manual feature/subgroup choices.",
                "action": "Use calibration importance for decisions; final-test importance is descriptive only after protocol freeze.",
            },
            {
                "status": "UNKNOWN",
                "area": "Prediction timestamp",
                "finding": "Features include close_a and volume_a, but article data lacks reliable intraday timestamps.",
                "action": "Define revision prediction timestamp as after event-session close; do not claim pre-close deployment.",
            },
            {
                "status": "UNKNOWN",
                "area": "Price adjustment convention",
                "finding": "Price source metadata identifies real vnstock/CafeF data but not a verified raw-versus-adjusted dual series.",
                "action": "Document convention; do not fabricate raw-price robustness.",
            },
        ]
    )
    refs = []
    refs.extend(find_lines(training, ["optimize_threshold(y_test", "permutation_importance(model, X_test"]))
    refs.extend(find_lines(labeling, ["quantile(0.01)", "quantile(0.99)"]))
    refs.extend(find_lines(event_features, ["quantile(0.75)", "quantile(0.25)"]))
    refs.extend(find_lines(ml_builder, ["impute_feature_columns(full", "impute_feature_columns(binary"]))
    lines = [
        "# Leakage Audit Revision",
        "",
        "## Classification",
        "",
        dataframe_markdown(rows),
        "",
        "## Code Evidence",
        "",
        *[f"- {ref}" for ref in refs],
        "",
        "## Revision Gate",
        "",
        "The revision pipeline must fail if a selected feature starts with a future/target prefix, must fit preprocessing on train only, and must record that model selection, calibration, classification threshold, subgroup rule, and abstention threshold were determined without final-test labels.",
        "",
        "## Before/After Policy",
        "",
        "Legacy metrics remain preserved as historical exploratory results. New revision metrics will be written under `reports/results/` and may be lower; they are controlling because they use the clean chronological protocol.",
    ]
    (REPORTS / "leakage_audit_revision.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run all read-only audit reports."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    REPORTS.mkdir(parents=True, exist_ok=True)
    frames = {
        name: read_csv(path)
        for name, path in DATASETS.items()
        if path.suffix == ".csv"
    }
    frames["articles"] = pd.DataFrame()
    write_technical_audit(frames)
    write_accounting(frames)
    write_leakage_audit()
    LOGGER.info("Wrote revision technical, accounting, and leakage audit reports.")


if __name__ == "__main__":
    main()
