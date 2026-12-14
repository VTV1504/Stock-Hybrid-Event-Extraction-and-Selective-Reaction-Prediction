"""Build thesis-ready tables and charts from final real-data outputs.

This script does not crawl, extract, collect prices, or retrain models. It only
packages final processed datasets and validated reports into assets for thesis
writing.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "reports" / "thesis_assets"
REPORT_DIR = ROOT / "reports"
DATA_DIR = ROOT / "data"


@dataclass
class Asset:
    name: str
    asset_type: str
    chapter: str
    description: str
    source: str
    status: str = "OK"


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    assets: list[Asset] = []
    lineage_rows: list[dict[str, Any]] = []

    data = load_final_data()
    lineage_rows.extend(build_lineage(data))

    assets.extend(build_dataset_assets(data))
    assets.extend(build_quality_assets(data))
    assets.extend(build_model_assets(data))
    assets.extend(build_event_specific_assets(data))
    assets.extend(build_reaction_assets(data))
    assets.extend(build_feature_importance_assets(data))
    assets.extend(build_robustness_assets(data))
    assets.extend(build_final_interpretation_assets(data))
    assets.extend(build_diagram_specs())

    write_asset_index(assets)
    write_result_summary(data)
    write_lineage_report(lineage_rows, assets)
    print_final_log(assets)


def load_final_data() -> dict[str, pd.DataFrame]:
    """Load final datasets and reports if available."""

    paths = {
        "articles": DATA_DIR / "raw" / "cafef_articles.jsonl",
        "events": DATA_DIR / "processed" / "extracted_events_validated.csv",
        "event_windows": DATA_DIR / "processed" / "event_windows.csv",
        "ml_full": DATA_DIR / "processed" / "ml_dataset_abnormal_full.csv",
        "ml_binary": DATA_DIR / "processed" / "ml_dataset_abnormal_binary.csv",
        "price": DATA_DIR / "raw" / "price_data.csv",
        "final_eval": REPORT_DIR / "final_evaluation_table.csv",
        "event_specific": REPORT_DIR / "event_specific_model_results.csv",
        "event_reaction": REPORT_DIR / "event_type_reaction_analysis.csv",
        "market_reaction": REPORT_DIR / "reaction_analysis_by_market_context.csv",
        "feature_importance": REPORT_DIR / "xgboost_feature_importance.csv",
        "event_specific_importance": REPORT_DIR / "event_specific_feature_importance.csv",
        "high_signal_validation": REPORT_DIR / "high_signal_subset_validation.csv",
        "yearly_stability": REPORT_DIR / "high_signal_yearly_stability.csv",
    }
    data: dict[str, pd.DataFrame] = {}
    for key, path in paths.items():
        if not path.exists():
            data[key] = pd.DataFrame()
            continue
        if path.suffix == ".jsonl":
            data[key] = read_jsonl(path)
        else:
            data[key] = pd.read_csv(path)
    return data


def read_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    rows.append({"raw_line": line})
    return pd.DataFrame(rows)


def build_dataset_assets(data: dict[str, pd.DataFrame]) -> list[Asset]:
    assets: list[Asset] = []
    articles = data["articles"]
    events = data["events"]
    windows = data["event_windows"]
    full = data["ml_full"]
    binary = data["ml_binary"]
    price = data["price"]
    overview_rows = [
        ("number_of_collected_articles", len(articles)),
        ("number_of_extracted_events", len(events)),
        ("valid_events", count_value(events, "validation_status", "valid")),
        ("warning_events", count_value(events, "validation_status", "warning")),
        ("invalid_events", count_value(events, "validation_status", "invalid")),
        ("number_of_usable_event_windows", len(windows)),
        ("number_of_rows_in_final_binary_dataset", len(binary)),
        ("number_of_tickers", safe_nunique(price, "ticker")),
        ("number_of_price_rows", len(price)),
        ("number_of_event_types", safe_nunique(full, "event_type")),
    ]
    source_dist = value_counts(price, "price_source")
    for source, count in source_dist.items():
        overview_rows.append((f"price_source_{source}", count))
    overview = table_with_trace(
        pd.DataFrame(overview_rows, columns=["metric", "value"]),
        "data/processed, data/raw, reports/final outputs",
    )
    write_table(overview, "table_dataset_overview", "Chapter 3/5", assets, "Final dataset overview")

    event_dist = value_counts_frame(full, "event_type", "event_type", "count")
    event_dist = table_with_trace(event_dist, "data/processed/ml_dataset_abnormal_full.csv")
    write_table(event_dist, "table_event_type_distribution", "Chapter 5", assets, "Event type distribution")
    bar_chart(event_dist, "event_type", "count", "Event Type Distribution", "Event type", "Count", "chart_event_type_distribution.png")
    assets.append(Asset("chart_event_type_distribution.png", "chart", "Chapter 5", "Event type distribution", "data/processed/ml_dataset_abnormal_full.csv"))

    price_dist = value_counts_frame(price, "price_source", "price_source", "count")
    price_dist = table_with_trace(price_dist, "data/raw/price_data.csv")
    bar_chart(price_dist, "price_source", "count", "Price Source Distribution", "Price source", "Rows", "chart_price_source_distribution.png")
    assets.append(Asset("chart_price_source_distribution.png", "chart", "Chapter 5", "Price source distribution", "data/raw/price_data.csv"))

    label_dist = value_counts_frame(binary, "label_abnormal_3d", "label", "count")
    bar_chart(label_dist, "label", "count", "Final Binary Label Distribution", "Label", "Count", "chart_label_distribution.png")
    assets.append(Asset("chart_label_distribution.png", "chart", "Chapter 5", "Binary label distribution", "data/processed/ml_dataset_abnormal_binary.csv"))

    years = pd.to_datetime(full.get("adjusted_event_date"), errors="coerce").dt.year.value_counts().sort_index()
    year_table = table_with_trace(years.reset_index().rename(columns={"adjusted_event_date": "year", "count": "count"}), "data/processed/ml_dataset_abnormal_full.csv")
    year_table.columns = ["year", "count", "source_report", "dataset_version", "generated_from"]
    write_table(year_table, "table_event_year_distribution", "Chapter 5", assets, "Event year distribution")
    bar_chart(year_table, "year", "count", "Event Year Distribution", "Year", "Count", "chart_event_year_distribution.png")
    assets.append(Asset("chart_event_year_distribution.png", "chart", "Chapter 5", "Event year distribution", "data/processed/ml_dataset_abnormal_full.csv"))
    return assets


def build_quality_assets(data: dict[str, pd.DataFrame]) -> list[Asset]:
    assets: list[Asset] = []
    events = data["events"]
    price = data["price"]
    windows = data["event_windows"]
    full = data["ml_full"]
    binary = data["ml_binary"]
    extraction = pd.DataFrame(
        [
            {
                "total_extracted_events": len(events),
                "events_with_ticker": non_missing(events, "ticker"),
                "events_with_ex_right_date": non_missing(events, "ex_right_date"),
                "recovered_ex_right_date": count_truthy(events, "ex_right_date_recovered"),
                "valid": count_value(events, "validation_status", "valid"),
                "warning": count_value(events, "validation_status", "warning"),
                "invalid": count_value(events, "validation_status", "invalid"),
                "missing_ticker_ratio": missing_ratio(events, "ticker"),
                "missing_date_ratio": missing_ratio(events, "ex_right_date"),
            }
        ]
    )
    write_table(table_with_trace(extraction, "data/processed/extracted_events_validated.csv"), "table_extraction_quality", "Chapter 4/5", assets, "Extraction quality summary")

    returns = price.sort_values(["ticker", "date"]).copy() if not price.empty else pd.DataFrame()
    if not returns.empty:
        returns["close"] = pd.to_numeric(returns["close"], errors="coerce")
        returns["daily_return"] = returns.groupby("ticker")["close"].pct_change()
    realism = pd.DataFrame(
        [
            {
                "total_price_rows": len(price),
                "total_tickers": safe_nunique(price, "ticker"),
                "daily_return_positive_ratio": float((returns["daily_return"] > 0).mean()) if "daily_return" in returns else None,
                "daily_return_negative_ratio": float((returns["daily_return"] < 0).mean()) if "daily_return" in returns else None,
                "monotonic_ticker_warning_count": monotonic_count(price),
                "mock_price_count": int(pd.to_numeric(price.get("is_mock_price"), errors="coerce").fillna(0).sum()) if not price.empty and "is_mock_price" in price else None,
            }
        ]
    )
    write_table(table_with_trace(realism, "data/raw/price_data.csv"), "table_price_realism", "Chapter 5", assets, "Price realism summary")

    window_summary = pd.DataFrame(
        [
            {
                "event_windows_built": len(windows),
                "ml_dataset_full_rows": len(full),
                "ml_dataset_binary_rows": len(binary),
                "dropped_due_to_missing_or_neutral_label": len(full) - len(binary),
                "dropped_due_to_missing_price": "N/A",
            }
        ]
    )
    write_table(table_with_trace(window_summary, "data/processed/event_windows.csv"), "table_event_window_summary", "Chapter 5", assets, "Event-window construction summary")
    return assets


def build_model_assets(data: dict[str, pd.DataFrame]) -> list[Asset]:
    assets: list[Asset] = []
    final_eval = data["final_eval"].copy()
    event_specific = data["event_specific"].copy()
    if not event_specific.empty:
        event_specific = event_specific[event_specific["status"].eq("trained")].copy()
        event_specific = event_specific.rename(columns={"event_model": "group", "F1": "F1", "ROC-AUC": "ROC-AUC"})
        existing_groups = set(final_eval.get("group", pd.Series(dtype=str)).astype(str))
        event_specific["group"] = event_specific["group"].apply(
            lambda value: f"event_specific_{value}" if str(value) in existing_groups else value
        )
        event_specific["samples"] = event_specific["sample_count"]
        event_specific["coverage"] = event_specific["coverage"]
        event_specific = event_specific[["group", "coverage", "samples", "accuracy", "precision", "recall", "F1", "ROC-AUC"]]
    combined = pd.concat([final_eval[["group", "coverage", "samples", "accuracy", "precision", "recall", "F1", "ROC-AUC"]], event_specific], ignore_index=True)
    combined = table_with_trace(combined, "reports/final_evaluation_table.csv; reports/event_specific_model_results.csv")
    write_table(combined, "table_final_model_comparison", "Chapter 6", assets, "Overall and event-specific model comparison")
    bar_chart(combined, "group", "accuracy", "Model Accuracy Comparison", "Group/subset", "Accuracy", "chart_model_accuracy_comparison.png", rotate=True, annotate="coverage")
    assets.append(Asset("chart_model_accuracy_comparison.png", "chart", "Chapter 6", "Model accuracy comparison", "reports/final_evaluation_table.csv; reports/event_specific_model_results.csv"))
    bar_chart(combined, "group", "ROC-AUC", "ROC-AUC Comparison", "Group/subset", "ROC-AUC", "chart_roc_auc_comparison.png", rotate=True)
    assets.append(Asset("chart_roc_auc_comparison.png", "chart", "Chapter 6", "ROC-AUC comparison", "reports/final_evaluation_table.csv; reports/event_specific_model_results.csv"))
    scatter_chart(combined, "coverage", "accuracy", "Coverage vs Accuracy", "Coverage", "Accuracy", "chart_coverage_vs_accuracy.png", label_col="group")
    assets.append(Asset("chart_coverage_vs_accuracy.png", "chart", "Chapter 6", "Coverage vs accuracy", "reports/final_evaluation_table.csv; reports/event_specific_model_results.csv"))
    scatter_chart(combined, "coverage", "ROC-AUC", "Coverage vs ROC-AUC", "Coverage", "ROC-AUC", "chart_coverage_vs_roc_auc.png", label_col="group")
    assets.append(Asset("chart_coverage_vs_roc_auc.png", "chart", "Chapter 6", "Coverage vs ROC-AUC", "reports/final_evaluation_table.csv; reports/event_specific_model_results.csv"))
    return assets


def build_event_specific_assets(data: dict[str, pd.DataFrame]) -> list[Asset]:
    assets: list[Asset] = []
    event_specific = table_with_trace(data["event_specific"], "reports/event_specific_model_results.csv")
    write_table(event_specific, "table_event_specific_models", "Chapter 6", assets, "Event-specific model results")
    trained = data["event_specific"][data["event_specific"].get("status", "").eq("trained")].copy()
    if not trained.empty:
        bar_chart(trained, "event_model", "accuracy", "Event-Specific Accuracy", "Event-specific model", "Accuracy", "chart_event_specific_accuracy.png", rotate=True)
        assets.append(Asset("chart_event_specific_accuracy.png", "chart", "Chapter 6", "Event-specific model accuracy", "reports/event_specific_model_results.csv"))
    insufficient = data["event_specific"][data["event_specific"].get("status", "").ne("trained")].copy()
    write_table(table_with_trace(insufficient, "reports/event_specific_model_results.csv"), "table_insufficient_sample_groups", "Chapter 6", assets, "Insufficient-sample groups")
    return assets


def build_reaction_assets(data: dict[str, pd.DataFrame]) -> list[Asset]:
    assets: list[Asset] = []
    reaction = data["event_reaction"].copy()
    if reaction.empty:
        return assets
    pivot_rows = []
    for event_type, group in reaction.groupby("event_type"):
        row = {"event_type": event_type}
        for horizon in ["1d", "3d"]:
            h = group[group["horizon"].eq(horizon)]
            if h.empty:
                continue
            item = h.iloc[0]
            row[f"avg_return_{horizon}"] = item.get("avg_stock_return")
            row[f"avg_abnormal_return_{horizon}"] = item.get("avg_abnormal_return")
            row[f"win_rate_{horizon}"] = item.get("win_rate")
        row["avg_volume_change"] = group[group["horizon"].eq("3d")].iloc[0].get("avg_volume_change") if not group[group["horizon"].eq("3d")].empty else None
        pivot_rows.append(row)
    reaction_table = table_with_trace(pd.DataFrame(pivot_rows), "reports/event_type_reaction_analysis.csv")
    write_table(reaction_table, "table_event_reaction_by_type", "Chapter 6", assets, "Event reaction by event type")
    h1 = reaction[reaction["horizon"].eq("1d")]
    bar_chart(h1, "event_type", "avg_abnormal_return", "Average 1d Abnormal Return by Event Type", "Event type", "Avg abnormal return 1d", "chart_event_reaction_abnormal_return_1d.png", rotate=True)
    assets.append(Asset("chart_event_reaction_abnormal_return_1d.png", "chart", "Chapter 6", "Average 1d abnormal return by event type", "reports/event_type_reaction_analysis.csv"))
    h3 = reaction[reaction["horizon"].eq("3d")]
    bar_chart(h3, "event_type", "win_rate", "3d Win Rate by Event Type", "Event type", "Win rate", "chart_event_type_win_rate.png", rotate=True)
    assets.append(Asset("chart_event_type_win_rate.png", "chart", "Chapter 6", "3d win rate by event type", "reports/event_type_reaction_analysis.csv"))
    market = table_with_trace(data["market_reaction"], "reports/reaction_analysis_by_market_context.csv")
    write_table(market, "table_reaction_by_market_context", "Chapter 6", assets, "Reaction by market context")
    mh = data["market_reaction"][data["market_reaction"].get("horizon", "").eq("3d")]
    if not mh.empty:
        bar_chart(mh, "market_context", "avg_abnormal_return", "3d Abnormal Return by Market Context", "Market context", "Avg abnormal return", "chart_market_context_reaction.png", rotate=True)
        assets.append(Asset("chart_market_context_reaction.png", "chart", "Chapter 6", "Market-context reaction", "reports/reaction_analysis_by_market_context.csv"))
    return assets


def build_feature_importance_assets(data: dict[str, pd.DataFrame]) -> list[Asset]:
    assets: list[Asset] = []
    importance = data["feature_importance"].copy()
    event_importance = data["event_specific_importance"].copy()
    top = normalize_importance(importance).head(20)
    write_table(table_with_trace(top, "reports/xgboost_feature_importance.csv"), "table_top_feature_importance", "Chapter 6", assets, "Top XGBoost feature importance")
    if not top.empty:
        barh_chart(top, "feature", "importance", "Top 20 Feature Importance", "Importance", "Feature", "chart_top20_feature_importance.png")
        assets.append(Asset("chart_top20_feature_importance.png", "chart", "Chapter 6", "Top 20 feature importance", "reports/xgboost_feature_importance.csv"))
    event_top = normalize_importance(event_importance).head(20)
    write_table(table_with_trace(event_top, "reports/event_specific_feature_importance.csv"), "table_event_specific_feature_importance", "Chapter 6", assets, "Event-specific feature importance")
    if not event_top.empty:
        barh_chart(event_top, "feature", "importance", "Event-Specific Feature Importance", "Importance", "Feature", "chart_event_specific_feature_importance.png")
        assets.append(Asset("chart_event_specific_feature_importance.png", "chart", "Chapter 6", "Event-specific feature importance", "reports/event_specific_feature_importance.csv"))
    return assets


def build_robustness_assets(data: dict[str, pd.DataFrame]) -> list[Asset]:
    assets: list[Asset] = []
    validation = table_with_trace(data["high_signal_validation"], "reports/high_signal_subset_validation.csv")
    write_table(validation, "table_high_signal_subset_validation", "Chapter 6", assets, "High-signal subset validation")
    yearly = table_with_trace(data["yearly_stability"], "reports/high_signal_yearly_stability.csv")
    write_table(yearly, "table_bearish_pretrend_robustness", "Chapter 6", assets, "Bearish pretrend/yearly robustness")
    ci_path = REPORT_DIR / "bearish_pretrend_final_validation.md"
    ci_text = ci_path.read_text(encoding="utf-8") if ci_path.exists() else ""
    ci_table = pd.DataFrame([{"source": str(ci_path), "confidence_interval": extract_between(ci_text, "accuracy_95pct_CI_wilson: ", "\n") or "N/A"}])
    write_table(table_with_trace(ci_table, "reports/bearish_pretrend_final_validation.md"), "table_bootstrap_confidence_intervals", "Chapter 6", assets, "Confidence interval summary")
    leakage_paths = list(REPORT_DIR.glob("*leakage*.md"))
    leakage = pd.DataFrame([{"report": path.name, "summary": first_lines(path, 5)} for path in leakage_paths])
    write_markdown_table(table_with_trace(leakage, "reports/*leakage*.md"), ASSET_DIR / "table_leakage_check_summary.md")
    assets.append(Asset("table_leakage_check_summary.md", "table", "Chapter 6", "Leakage check summary", "reports/*leakage*.md"))
    return assets


def build_final_interpretation_assets(data: dict[str, pd.DataFrame]) -> list[Asset]:
    text = "\n".join(
        [
            "# Final Findings for Chapter 6",
            "",
            "1. All-event prediction is noisy because corporate actions have heterogeneous economic mechanisms and market contexts.",
            "2. Event-specific and regime-specific filtering improves accuracy, but at reduced coverage.",
            "3. Rights issue and cash dividend models show stronger predictive structure in the current final reports, with sample-size caveats.",
            "4. Bearish pretrend remains the strongest validated market context candidate.",
            "5. Domain-zone filtering outperforms pure probability-based confidence filtering.",
            "6. Some groups are excluded because they do not meet the minimum sample-size threshold.",
            "7. The final system is a selective prediction framework, not a universal predictor.",
        ]
    )
    (ASSET_DIR / "final_findings_for_chapter6.md").write_text(text, encoding="utf-8")
    return [Asset("final_findings_for_chapter6.md", "table", "Chapter 6", "Final findings narrative", "reports/final_*; reports/event_specific_*")]


def build_diagram_specs() -> list[Asset]:
    text = """# Diagram Specifications

## 1. Overall System Architecture
News -> extraction -> validation -> price windows -> features -> labels -> XGBoost -> selective output -> reaction analysis

Recommended visual layout: left-to-right pipeline with two side annotations:
- LLM is used only for information extraction.
- XGBoost is the central prediction model.

## 2. Selective Prediction Logic
Event -> signal zone qualification -> high/medium/low signal -> predict or abstain

Decision notes:
- high_signal: prediction allowed with coverage and validation warning.
- medium_signal: cautious prediction.
- low_signal: abstain.

## 3. Event Reaction Analysis
Corporate action -> event window -> abnormal return/CAR/volume shock -> reaction profile

Recommended visual layout: event type blocks feeding into event-window metrics and descriptive reaction profiles.
"""
    (ASSET_DIR / "diagram_specs.md").write_text(text, encoding="utf-8")
    return [Asset("diagram_specs.md", "table", "Chapter 4/6", "Diagram specifications", "methodology and final reports")]


def build_lineage(data: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    rows = []
    files = [
        DATA_DIR / "raw" / "price_data.csv",
        DATA_DIR / "processed" / "event_windows.csv",
        DATA_DIR / "processed" / "ml_dataset_abnormal_full.csv",
        DATA_DIR / "processed" / "ml_dataset_abnormal_binary.csv",
        REPORT_DIR / "final_evaluation_table.csv",
        REPORT_DIR / "event_specific_model_results.csv",
        REPORT_DIR / "high_signal_subset_validation.csv",
    ]
    for path in files:
        status, reason = validate_source(path, data)
        stat = path.stat() if path.exists() else None
        rows.append(
            {
                "file": str(path.relative_to(ROOT)) if path.exists() else str(path),
                "status": status,
                "reason": reason,
                "timestamp": pd.to_datetime(stat.st_mtime, unit="s").isoformat() if stat else "not available",
                "size_bytes": stat.st_size if stat else None,
                "source": infer_source_name(path),
            }
        )
    return rows


def validate_source(path: Path, data: dict[str, pd.DataFrame]) -> tuple[str, str]:
    if not path.exists():
        return "NOT_AVAILABLE", "missing input file"
    text = ""
    if path.suffix in {".md", ".txt"} or ("reports" in str(path) and path.suffix == ".csv"):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
        except Exception:
            text = ""
    invalid_tokens = ["smoke", "demo", "toy", "synthetic", "dummy"]
    if any(token in text for token in invalid_tokens):
        return "INVALID_FOR_THESIS", "contains invalid token such as smoke/demo/toy/synthetic/dummy"
    if path.name == "price_data.csv":
        price = data.get("price", pd.DataFrame())
        if "price_source" in price and price["price_source"].astype(str).str.lower().str.contains("mock|synthetic|dummy").any():
            return "INVALID_FOR_THESIS", "price source contains mock/synthetic/dummy"
        if "is_mock_price" in price and pd.to_numeric(price["is_mock_price"], errors="coerce").fillna(0).sum() > 0:
            return "INVALID_FOR_THESIS", "mock price rows found"
        if safe_nunique(price, "ticker") < 20:
            return "INVALID_FOR_THESIS", "ticker count below thesis threshold"
    if path.name == "event_windows.csv" and len(data.get("event_windows", pd.DataFrame())) < 500:
        return "INVALID_FOR_THESIS", "event_windows below 500 rows"
    if path.name == "ml_dataset_abnormal_binary.csv":
        binary = data.get("ml_binary", pd.DataFrame())
        if len(binary) < 500:
            return "INVALID_FOR_THESIS", "ml_dataset below 500 rows"
        labels = binary.get("label_abnormal_3d", pd.Series(dtype=object)).dropna().astype(str).unique().tolist()
        if len(labels) < 2:
            return "INVALID_FOR_THESIS", "binary label has fewer than two classes"
    return "USED", "passes final real-data filters"


def write_asset_index(assets: list[Asset]) -> None:
    frame = pd.DataFrame([asset.__dict__ for asset in assets])
    write_markdown_table(frame, ASSET_DIR / "asset_index.md")
    frame.to_csv(ASSET_DIR / "asset_index.csv", index=False)


def write_result_summary(data: dict[str, pd.DataFrame]) -> None:
    final_eval = data["final_eval"]
    event_specific = data["event_specific"]
    reaction = data["event_reaction"]
    lines = [
        "# Thesis Result Summary",
        "",
        "## Dataset Statistics",
        "",
        f"- event_windows rows: {len(data['event_windows'])}",
        f"- abnormal_full rows: {len(data['ml_full'])}",
        f"- abnormal_binary rows: {len(data['ml_binary'])}",
        f"- price rows: {len(data['price'])}",
        f"- tickers: {safe_nunique(data['price'], 'ticker')}",
        "",
        "## Main Model Results",
        "",
        markdown_table(final_eval),
        "",
        "## Event-Specific Findings",
        "",
        markdown_table(event_specific),
        "",
        "## Reaction Analysis Findings",
        "",
        markdown_table(reaction[reaction.get("horizon", "").eq("3d")] if not reaction.empty else reaction),
        "",
        "## Limitations",
        "",
        "- Selective subsets have smaller sample sizes than all-event prediction.",
        "- Some event-specific groups are marked insufficient sample.",
        "- Market benchmark uses available price universe when VNINDEX is absent.",
        "- Extraction uncertainty remains part of the pipeline risk.",
    ]
    (ASSET_DIR / "thesis_result_summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_lineage_report(rows: list[dict[str, Any]], assets: list[Asset]) -> None:
    lines = ["# Data Lineage Report", "", "## Source Files", "", markdown_table(pd.DataFrame(rows)), "", "## Generated Assets", "", markdown_table(pd.DataFrame([asset.__dict__ for asset in assets]))]
    (ASSET_DIR / "data_lineage_report.md").write_text("\n".join(lines), encoding="utf-8")


def table_with_trace(df: pd.DataFrame, source: str) -> pd.DataFrame:
    output = df.copy()
    output["source_report"] = source
    output["dataset_version"] = "final_real_price_abnormal_label_dataset"
    output["generated_from"] = "scripts/build_thesis_assets.py"
    return output


def write_table(df: pd.DataFrame, stem: str, chapter: str, assets: list[Asset], description: str) -> None:
    csv_path = ASSET_DIR / f"{stem}.csv"
    md_path = ASSET_DIR / f"{stem}.md"
    df.to_csv(csv_path, index=False)
    write_markdown_table(df, md_path)
    source = str(df["source_report"].iloc[0]) if "source_report" in df and len(df) else "not available"
    assets.append(Asset(csv_path.name, "table", chapter, description, source))
    assets.append(Asset(md_path.name, "table", chapter, description, source))


def write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    path.write_text(markdown_table(df), encoding="utf-8")


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows_"
    frame = df.copy()
    for col in frame.columns:
        frame[col] = frame[col].astype(str)
    headers = frame.columns.tolist()
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(row[col].replace("\n", " ") for col in headers) + " |")
    return "\n".join(lines)


def bar_chart(df: pd.DataFrame, x: str, y: str, title: str, xlabel: str, ylabel: str, filename: str, rotate: bool = False, annotate: str | None = None) -> None:
    clean = df.dropna(subset=[x, y]).copy()
    if clean.empty:
        return
    plt.figure(figsize=(12, 7), dpi=180)
    bars = plt.bar(clean[x].astype(str), pd.to_numeric(clean[y], errors="coerce"))
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if rotate:
        plt.xticks(rotation=35, ha="right")
    if annotate and annotate in clean:
        for bar, value in zip(bars, clean[annotate]):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"cov={float(value):.2f}" if is_number(value) else str(value), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(ASSET_DIR / filename)
    plt.close()


def barh_chart(df: pd.DataFrame, y_col: str, x_col: str, title: str, xlabel: str, ylabel: str, filename: str) -> None:
    clean = df.dropna(subset=[y_col, x_col]).head(20).copy()
    if clean.empty:
        return
    clean = clean.iloc[::-1]
    plt.figure(figsize=(12, 8), dpi=180)
    plt.barh(clean[y_col].astype(str), pd.to_numeric(clean[x_col], errors="coerce"))
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(ASSET_DIR / filename)
    plt.close()


def scatter_chart(df: pd.DataFrame, x: str, y: str, title: str, xlabel: str, ylabel: str, filename: str, label_col: str) -> None:
    clean = df.dropna(subset=[x, y]).copy()
    if clean.empty:
        return
    plt.figure(figsize=(10, 7), dpi=180)
    plt.scatter(pd.to_numeric(clean[x], errors="coerce"), pd.to_numeric(clean[y], errors="coerce"))
    for _, row in clean.iterrows():
        plt.annotate(str(row[label_col]), (float(row[x]), float(row[y])), fontsize=8, xytext=(4, 4), textcoords="offset points")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(ASSET_DIR / filename)
    plt.close()


def normalize_importance(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "importance" not in df:
        return pd.DataFrame()
    output = df.copy()
    output["importance"] = pd.to_numeric(output["importance"], errors="coerce")
    return output.sort_values("importance", ascending=False)


def value_counts(df: pd.DataFrame, column: str) -> dict[str, int]:
    if df.empty or column not in df:
        return {}
    return df[column].fillna("missing").astype(str).value_counts().to_dict()


def value_counts_frame(df: pd.DataFrame, column: str, name_col: str, count_col: str) -> pd.DataFrame:
    counts = value_counts(df, column)
    return pd.DataFrame([{name_col: key, count_col: value} for key, value in counts.items()])


def count_value(df: pd.DataFrame, column: str, value: str) -> int:
    if df.empty or column not in df:
        return 0
    return int(df[column].astype(str).str.lower().eq(value.lower()).sum())


def non_missing(df: pd.DataFrame, column: str) -> int:
    return int(df[column].notna().sum()) if not df.empty and column in df else 0


def missing_ratio(df: pd.DataFrame, column: str) -> float | None:
    if df.empty or column not in df:
        return None
    return float(df[column].isna().mean())


def count_truthy(df: pd.DataFrame, column: str) -> int:
    if df.empty or column not in df:
        return 0
    return int(pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int).sum())


def safe_nunique(df: pd.DataFrame, column: str) -> int:
    return int(df[column].nunique()) if not df.empty and column in df else 0


def monotonic_count(price: pd.DataFrame) -> int:
    if price.empty or "ticker" not in price or "close" not in price:
        return 0
    count = 0
    for _, group in price.sort_values(["ticker", "date"]).groupby("ticker"):
        close = pd.to_numeric(group["close"], errors="coerce").dropna()
        if len(close) > 2 and close.is_monotonic_increasing:
            count += 1
    return count


def first_lines(path: Path, n: int) -> str:
    try:
        return " ".join(path.read_text(encoding="utf-8", errors="ignore").splitlines()[:n])
    except Exception:
        return "N/A"


def extract_between(text: str, start: str, end: str) -> str | None:
    if start not in text:
        return None
    tail = text.split(start, 1)[1]
    return tail.split(end, 1)[0].strip()


def infer_source_name(path: Path) -> str:
    if "price" in path.name:
        return "real price data"
    if "ml_dataset" in path.name:
        return "final ML dataset"
    if "report" in str(path):
        return "final report"
    return "processed data"


def is_number(value: Any) -> bool:
    try:
        float(value)
        return not math.isnan(float(value))
    except Exception:
        return False


def print_final_log(assets: list[Asset]) -> None:
    tables = sum(1 for asset in assets if asset.asset_type == "table")
    charts = sum(1 for asset in assets if asset.asset_type == "chart")
    print(f"tables_created={tables}")
    print(f"charts_created={charts}")
    print(f"asset_dir={ASSET_DIR}")
    print("important_assets_by_chapter:")
    print("- Chapter 3/5: table_dataset_overview, chart_event_type_distribution, chart_label_distribution")
    print("- Chapter 4/5: table_extraction_quality, table_event_window_summary, diagram_specs")
    print("- Chapter 6: table_final_model_comparison, chart_coverage_vs_accuracy, table_event_specific_models")
    print("- Chapter 6 reaction: table_event_reaction_by_type, chart_event_reaction_abnormal_return_1d")
    print("- Robustness: table_high_signal_subset_validation, table_bearish_pretrend_robustness")


if __name__ == "__main__":
    main()
