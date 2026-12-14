"""Generate the confirmatory T+3 risk-coverage comparison figure."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = (
    ROOT / "reports" / "experiments" / "revision-v1-clean-20260826-r2"
)
OUTPUT_PATH = Path(__file__).resolve().parent / "figures" / "t3_risk_coverage.png"


def load_curve(filename: str) -> pd.DataFrame:
    """Load and sort one controlling risk-coverage artifact."""

    frame = pd.read_csv(EXPERIMENT_DIR / filename)
    return frame.sort_values("coverage")


def main() -> None:
    """Render Random Forest and XGBoost T+3 risk-coverage curves."""

    curves = {
        "Random Forest": load_curve("random_forest_tplus3_risk_coverage.csv"),
        "XGBoost": load_curve("xgboost_tplus3_risk_coverage.csv"),
    }
    colors = {"Random Forest": "#1f5a94", "XGBoost": "#b54a35"}

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    for label, frame in curves.items():
        ax.plot(
            frame["coverage"],
            frame["risk"],
            marker="o",
            markersize=3.2,
            linewidth=1.7,
            color=colors[label],
            label=label,
        )
        full = frame.loc[frame["coverage"].idxmax()]
        ax.scatter(
            [full["coverage"]],
            [full["risk"]],
            s=28,
            facecolors="white",
            edgecolors=colors[label],
            linewidths=1.3,
            zorder=4,
        )

    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective risk")
    ax.set_xlim(0.08, 1.02)
    ax.set_ylim(0.15, 0.50)
    ax.grid(True, color="#d5d5d5", linewidth=0.55, alpha=0.8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.tick_params(labelsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.35)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
