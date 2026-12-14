"""Generate sample selective prediction outputs for existing events."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_research_xgboost import select_feature_columns  # noqa: E402
from src.output.event_prediction_output import build_prediction_output  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate sample event prediction output JSON.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/ml_dataset_abnormal_full.csv"))
    parser.add_argument("--validation", type=Path, default=Path("reports/high_signal_subset_validation.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/xgboost_abnormal_1d.pkl"))
    parser.add_argument("--limit", type=int, default=50)
    return parser.parse_args()


def load_probabilities(df: pd.DataFrame, features: list[str], model_path: Path) -> list[float | None]:
    """Return model probabilities if the saved model can be used."""

    if not model_path.exists():
        return [None] * len(df)
    try:
        with model_path.open("rb") as file:
            model = pickle.load(file)
        return model.predict_proba(df[features])[:, 1].tolist()
    except Exception:
        return [None] * len(df)


def main() -> None:
    args = parse_args()
    Path("outputs").mkdir(exist_ok=True)
    full_df = pd.read_csv(args.dataset)
    features = select_feature_columns(full_df)
    df = full_df.head(args.limit).copy()
    validation = pd.read_csv(args.validation)
    reaction = load_reaction_profiles()
    probabilities = load_probabilities(df, features, args.model)
    outputs = [
        build_prediction_output(row, probabilities[idx], validation, reaction_profile_for(row, reaction)).to_dict()
        for idx, (_, row) in enumerate(df.iterrows())
    ]
    Path("outputs/sample_prediction_output.json").write_text(
        json.dumps(outputs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_reaction_profiles() -> pd.DataFrame:
    """Load event-type reaction profile if available."""

    path = Path("reports/event_type_reaction_analysis.csv")
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def reaction_profile_for(row: pd.Series, reaction: pd.DataFrame) -> pd.Series | None:
    """Return 3d reaction profile for event type."""

    if reaction.empty:
        return None
    event_type = row.get("event_type")
    match = reaction[(reaction["event_type"].eq(event_type)) & (reaction["horizon"].eq("3d"))]
    if match.empty and event_type == "mixed_dividend":
        match = reaction[(reaction["event_type"].eq("mixed_event")) & (reaction["horizon"].eq("3d"))]
    return None if match.empty else match.iloc[0]


if __name__ == "__main__":
    main()
