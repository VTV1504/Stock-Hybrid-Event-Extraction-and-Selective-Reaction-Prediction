"""Build short-term versus T+10 comparison assets for thesis writing."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.tabular_training import dataframe_to_markdown, save_bar_chart

LOGGER = logging.getLogger(__name__)

REPORTS_DIR = Path("reports")
ASSET_DIR = Path("reports/thesis_assets")


def best_t10_rows(t10: pd.DataFrame) -> pd.DataFrame:
    """Select best T+10 row per subset by accuracy then ROC-AUC."""

    trained = t10[t10["status"].eq("trained")].copy()
    trained["horizon"] = "T+10"
    trained["group"] = trained["subset"]
    trained["interpretation_note"] = trained.apply(
        lambda row: f"Best T+10 model for {row['subset']}: {row['model']}.", axis=1
    )
    return (
        trained.sort_values(["subset", "accuracy", "ROC-AUC"], ascending=[True, False, False])
        .groupby("subset", as_index=False)
        .head(1)
    )


def current_reference_rows() -> pd.DataFrame:
    """Read existing selected short-term reference rows."""

    final_path = REPORTS_DIR / "final_evaluation_table.csv"
    if not final_path.exists():
        return pd.DataFrame()
    current = pd.read_csv(final_path)
    current = current.rename(columns={"group": "group"})
    current["horizon"] = "current_short_term_selected"
    current["model"] = "XGBoost"
    current["interpretation_note"] = current.get(
        "interpretation",
        "Existing final selected short-term result from the main report.",
    )
    return current


def main() -> None:
    """Write horizon comparison outputs."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t10_path = REPORTS_DIR / "t10_exright_model_results.csv"
    if not t10_path.exists():
        raise FileNotFoundError("Run scripts/train_t10_models.py first.")
    t10_best = best_t10_rows(pd.read_csv(t10_path))
    current = current_reference_rows()
    columns = ["group", "horizon", "model", "samples", "accuracy", "F1", "ROC-AUC", "interpretation_note"]
    current = current.reindex(columns=columns)
    t10_best = t10_best.reindex(columns=columns)
    comparison = pd.concat([current, t10_best], ignore_index=True)
    comparison.to_csv(REPORTS_DIR / "t10_vs_existing_horizon_comparison.csv", index=False)
    comparison.to_csv(ASSET_DIR / "table_horizon_comparison.csv", index=False)
    (ASSET_DIR / "table_horizon_comparison.md").write_text(dataframe_to_markdown(comparison), encoding="utf-8")
    lines = [
        "# T+10 Versus Existing Horizon Comparison",
        "",
        "The existing final rows are the selected short-term results already used in the thesis pipeline.",
        "The T+10 rows are the best model per subset from the ex-right anchored T+10 experiment.",
        "The T+10 branch is an additional medium-term robustness experiment, not a replacement for the main result.",
        "",
        dataframe_to_markdown(comparison),
    ]
    (REPORTS_DIR / "t10_vs_existing_horizon_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    plot_df = comparison[comparison["accuracy"].notna()].copy()
    plot_df["plot_label"] = plot_df["group"].astype(str) + " / " + plot_df["horizon"].astype(str)
    save_bar_chart(
        plot_df,
        ASSET_DIR / "chart_horizon_comparison_accuracy.png",
        "accuracy",
        "Short-Term vs T+10 Accuracy",
        label_column="plot_label",
    )
    LOGGER.info("Wrote horizon comparison with %s rows", len(comparison))
    print(f"horizon_comparison_rows={len(comparison)}")


if __name__ == "__main__":
    main()
