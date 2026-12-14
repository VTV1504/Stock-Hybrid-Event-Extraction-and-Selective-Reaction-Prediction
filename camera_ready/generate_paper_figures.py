"""Generate the result figures used by the IEEE paper."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = Path(__file__).resolve().parent
FIGURE_DIR = PAPER_DIR / "figures"
EXPERIMENT_DIR = (
    ROOT / "reports" / "experiments" / "revision-v1-clean-20260826-r2"
)
ROLLING_PATH = ROOT / "reports" / "results" / "temporal" / "rolling_origin_tplus3.csv"
MODEL_METRICS_PATH = EXPERIMENT_DIR / "revision_model_metrics.csv"

COLORS = {
    "Logistic Regression": "#4c78a8",
    "Random Forest": "#f28e2b",
    "XGBoost": "#3a923a",
}
LINESTYLES = {"Logistic Regression": ":", "Random Forest": "--", "XGBoost": "-"}
MARKERS = {"Logistic Regression": "s", "Random Forest": "o", "XGBoost": "^"}


def style_axis(axis: plt.Axes) -> None:
    """Apply a compact paper-oriented plotting style."""

    axis.grid(True, color="#d7d7d7", linewidth=0.55, alpha=0.8)
    axis.tick_params(labelsize=7.5)
    axis.spines[["top", "right"]].set_visible(False)


def load_curve(model: str, horizon: int) -> pd.DataFrame:
    """Load one controlling risk-coverage artifact."""

    path = EXPERIMENT_DIR / f"{model}_tplus{horizon}_risk_coverage.csv"
    return pd.read_csv(path).sort_values("coverage")


def generate_horizon_discrimination() -> None:
    """Plot confirmatory balanced accuracy and ROC-AUC by horizon."""

    metrics = pd.read_csv(MODEL_METRICS_PATH)
    model_labels = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
    }
    metrics = metrics[
        metrics["model"].isin(model_labels)
        & metrics["horizon"].isin([3, 5, 10])
    ].copy()

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.35), sharex=True)
    panels = [
        ("final_balanced_accuracy", "Balanced accuracy"),
        ("final_roc_auc", "ROC-AUC"),
    ]
    for axis, (column, title) in zip(axes, panels):
        for model, label in model_labels.items():
            subset = metrics.loc[metrics["model"] == model].sort_values("horizon")
            axis.plot(
                subset["horizon"],
                subset[column],
                marker=MARKERS[label],
                linestyle=LINESTYLES[label],
                markersize=4,
                linewidth=1.6,
                color=COLORS[label],
                label=label,
            )
        axis.axhline(0.5, color="#666666", linestyle="--", linewidth=0.9)
        axis.annotate(
            "T+1 blocked",
            xy=(1, 0.5),
            xytext=(1.35, 0.66),
            fontsize=7,
            color="#555555",
            arrowprops={"arrowstyle": "->", "color": "#777777", "lw": 0.8},
        )
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("Horizon (trading sessions)", fontsize=8)
        axis.set_xticks([1, 3, 5, 10])
        axis.set_xlim(0.7, 10.3)
        axis.set_ylim(0.25, 0.72)
        style_axis(axis)
    axes[0].set_ylabel("Metric", fontsize=8)
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(pad=0.45, w_pad=1.0)
    fig.savefig(
        FIGURE_DIR / "confirmatory_horizon_discrimination.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(FIGURE_DIR / "confirmatory_horizon_discrimination.pdf", bbox_inches="tight")
    plt.close(fig)


def generate_risk_coverage() -> None:
    """Plot full RF/XGBoost risk-coverage curves for confirmatory horizons."""

    metrics = pd.read_csv(MODEL_METRICS_PATH)
    model_labels = {
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.2), sharey=True)
    for axis, horizon in zip(axes, [3, 5, 10]):
        for model, label in model_labels.items():
            curve = load_curve(model, horizon)
            axis.plot(
                curve["coverage"],
                curve["risk"],
                marker=MARKERS[label],
                linestyle=LINESTYLES[label],
                markersize=2.7,
                linewidth=1.45,
                color=COLORS[label],
                label=label,
            )
            selected = metrics.loc[
                (metrics["model"] == model) & (metrics["horizon"] == horizon)
            ].iloc[0]
            axis.scatter(
                [selected["selective_coverage"]],
                [selected["selective_risk"]],
                marker="*",
                s=48,
                facecolors="#222222",
                edgecolors="white",
                linewidths=0.5,
                zorder=5,
            )
        axis.set_title(f"T+{horizon}", fontsize=9)
        axis.set_xlabel("Coverage", fontsize=8)
        axis.set_xlim(0.08, 1.02)
        axis.set_ylim(0.15, 0.62)
        style_axis(axis)
    axes[0].set_ylabel("Selective risk", fontsize=8)
    axes[0].legend(frameon=False, fontsize=6.8, loc="upper left")
    fig.tight_layout(pad=0.4, w_pad=0.8)
    fig.savefig(
        FIGURE_DIR / "risk_coverage_confirmatory_horizons.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(FIGURE_DIR / "risk_coverage_confirmatory_horizons.pdf", bbox_inches="tight")
    plt.close(fig)


def generate_rolling_origin() -> None:
    """Plot yearly T+3 discrimination, prevalence, and calibration shift."""

    rolling = pd.read_csv(ROLLING_PATH)
    years = rolling["test_year"]
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.25))

    left_series = [
        ("balanced_accuracy", "Balanced accuracy", "#f28e2b"),
        ("roc_auc", "ROC-AUC", "#d62728"),
        ("pr_auc", "PR-AUC", "#7b5fb5"),
    ]
    for index, (column, label, color) in enumerate(left_series):
        axes[0].plot(
            years,
            rolling[column],
            marker=["o", "s", "^"][index],
            linestyle=["--", "-", ":"][index],
            markersize=4,
            linewidth=1.55,
            label=label,
            color=color,
        )
    axes[0].axhline(0.5, color="#777777", linestyle="--", linewidth=0.8)
    axes[0].set_title("Discrimination by test year", fontsize=9)
    axes[0].set_ylabel("Metric", fontsize=8)
    axes[0].legend(frameon=False, fontsize=6.8, loc="best")

    right_series = [
        ("test_positive_prevalence", "Positive prevalence", "#1f77b4"),
        ("calibrated_ece", "Calibrated ECE", "#2ca02c"),
    ]
    for index, (column, label, color) in enumerate(right_series):
        axes[1].plot(
            years,
            rolling[column],
            marker=["o", "s"][index],
            linestyle=["-", "--"][index],
            markersize=4,
            linewidth=1.55,
            label=label,
            color=color,
        )
    axes[1].set_title("Prevalence and calibration shift", fontsize=9)
    axes[1].legend(frameon=False, fontsize=6.8, loc="best")

    for axis in axes:
        axis.set_xlabel("Out-of-time test year", fontsize=8)
        axis.set_xticks(years)
        axis.set_ylim(0.0, 0.78)
        style_axis(axis)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(
        FIGURE_DIR / "rolling_origin_tplus3.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(FIGURE_DIR / "rolling_origin_tplus3.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Generate all artifact-backed figures for the main paper."""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    generate_horizon_discrimination()
    generate_risk_coverage()
    generate_rolling_origin()


if __name__ == "__main__":
    main()
