"""Train event-specific XGBoost models with event-reaction features."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_research_xgboost import (  # noqa: E402
    feature_importance,
    select_feature_columns,
    train_experiment,
)
from src.features.event_specific_features import add_event_specific_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train event-specific XGBoost models.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/ml_dataset_abnormal_full.csv"))
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--min-samples", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def event_groups(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    groups = []
    normalized = df.copy()
    normalized["event_bucket"] = normalized["event_type"].replace({"mixed_dividend": "mixed_event"})
    for bucket in ["cash_dividend", "stock_dividend", "rights_issue", "mixed_event"]:
        groups.append((bucket, normalized[normalized["event_bucket"].eq(bucket)].copy()))
        groups.append((f"{bucket}_bearish_pretrend", normalized[normalized["event_bucket"].eq(bucket) & normalized["bearish_pretrend"].eq(1)].copy()))
    return groups


def main() -> None:
    args = parse_args()
    Path("reports").mkdir(exist_ok=True)
    df = add_event_specific_features(pd.read_csv(args.dataset)).replace({pd.NA: None})
    features = leakage_safe_event_features(select_feature_columns(df))
    target = f"label_abnormal_{args.horizon}d"
    rows: list[dict[str, Any]] = []
    importance_frames = []
    for name, group in event_groups(df):
        binary_count = int(group[target].isin([0, 1, "0", "1"]).sum())
        if binary_count < args.min_samples:
            rows.append(
                {
                    "event_model": name,
                    "status": "skipped_insufficient_samples",
                    "sample_count": binary_count,
                    "coverage": binary_count / max(int(df[target].isin([0, 1, "0", "1"]).sum()), 1),
                }
            )
            continue
        metric, _, importance, _, _ = train_experiment(
            group,
            features,
            target,
            args.horizon,
            f"event_specific_{name}",
            args.random_state,
            save_model=False,
        )
        if not metric:
            rows.append({"event_model": name, "status": "skipped_training_failed", "sample_count": binary_count})
            continue
        rows.append(
            {
                "event_model": name,
                "status": "trained",
                "sample_count": binary_count,
                "coverage": binary_count / max(int(df[target].isin([0, 1, "0", "1"]).sum()), 1),
                "accuracy": metric["accuracy"],
                "precision": metric["precision"],
                "recall": metric["recall"],
                "F1": metric["f1"],
                "ROC-AUC": metric["roc_auc"],
            }
        )
        top = importance.sort_values("importance", ascending=False).head(20).copy()
        top["event_model"] = name
        importance_frames.append(top)
    results = pd.DataFrame(rows)
    results.to_csv("reports/event_specific_model_results.csv", index=False)
    importance_result = pd.concat(importance_frames, ignore_index=True) if importance_frames else pd.DataFrame()
    importance_result.to_csv("reports/event_specific_feature_importance.csv", index=False)
    write_reports(results, importance_result)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows_"
    frame = df.copy().astype(str)
    headers = frame.columns.tolist()
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(row[col] for col in headers) + " |")
    return "\n".join(lines)


def leakage_safe_event_features(features: list[str]) -> list[str]:
    """Remove future-window variables from event-specific model inputs."""

    blocked_prefixes = ("close_a_plus_", "volume_a_plus_", "post_return_", "stock_return_", "abnormal_return_", "label_")
    return [feature for feature in features if not feature.startswith(blocked_prefixes) and "_plus_" not in feature]


def write_reports(results: pd.DataFrame, importance: pd.DataFrame) -> None:
    trained = results[results["status"].eq("trained")].sort_values("accuracy", ascending=False)
    lines = [
        "# Event-Specific Model Results",
        "",
        markdown_table(trained),
        "",
        "Skipped models indicate insufficient binary samples for reliable event-specific training.",
    ]
    Path("reports/event_specific_model_results.md").write_text("\n".join(lines), encoding="utf-8")

    top = importance.sort_values("importance", ascending=False).head(40) if not importance.empty else pd.DataFrame()
    interp = [
        "# Event-Specific Feature Interpretation",
        "",
        markdown_table(top[["event_model", "feature", "importance", "importance_type", "intuition"]] if not top.empty else top),
        "",
        "Financial interpretation should focus on leakage-safe pre-event variables: event size, dividend yield, rights discount, pretrend, volume shock, and market context.",
    ]
    Path("reports/event_specific_interpretation.md").write_text("\n".join(interp), encoding="utf-8")


if __name__ == "__main__":
    main()
