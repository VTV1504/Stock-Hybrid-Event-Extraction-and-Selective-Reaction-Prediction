"""Update thesis asset index and LaTeX guidance after final baseline/T+10 experiments."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.tabular_training import dataframe_to_markdown

ASSET_DIR = Path("reports/thesis_assets")
REPORTS_DIR = Path("reports")


NEW_ASSETS = [
    {
        "name": "table_baseline_model_comparison.csv",
        "asset_type": "table",
        "chapter": "Chapter 6",
        "description": "Baseline model comparison with XGBoost retrained on the same dataset and split",
        "source": "reports/baseline_model_comparison.csv",
        "status": "OK",
    },
    {
        "name": "table_baseline_model_comparison.md",
        "asset_type": "table",
        "chapter": "Chapter 6",
        "description": "Baseline model comparison markdown table",
        "source": "reports/baseline_model_comparison.csv",
        "status": "OK",
    },
    {
        "name": "chart_baseline_model_comparison_accuracy.png",
        "asset_type": "chart",
        "chapter": "Chapter 6",
        "description": "Baseline model accuracy comparison",
        "source": "reports/baseline_model_comparison.csv",
        "status": "OK",
    },
    {
        "name": "chart_baseline_model_comparison_roc_auc.png",
        "asset_type": "chart",
        "chapter": "Chapter 6",
        "description": "Baseline model ROC-AUC comparison",
        "source": "reports/baseline_model_comparison.csv",
        "status": "OK",
    },
    {
        "name": "table_baseline_subset_comparison.csv",
        "asset_type": "table",
        "chapter": "Chapter 6",
        "description": "Baseline comparison on high-signal/event subsets",
        "source": "reports/baseline_subset_comparison.csv",
        "status": "OK",
    },
    {
        "name": "chart_baseline_subset_accuracy.png",
        "asset_type": "chart",
        "chapter": "Chapter 6",
        "description": "Subset baseline accuracy comparison",
        "source": "reports/baseline_subset_comparison.csv",
        "status": "OK",
    },
    {
        "name": "table_t10_exright_model_results.csv",
        "asset_type": "table",
        "chapter": "Chapter 6",
        "description": "Medium-term T+10 ex-right anchored model results",
        "source": "reports/t10_exright_model_results.csv",
        "status": "OK",
    },
    {
        "name": "chart_t10_exright_accuracy.png",
        "asset_type": "chart",
        "chapter": "Chapter 6",
        "description": "T+10 model accuracy comparison",
        "source": "reports/t10_exright_model_results.csv",
        "status": "OK",
    },
    {
        "name": "chart_t10_exright_roc_auc.png",
        "asset_type": "chart",
        "chapter": "Chapter 6",
        "description": "T+10 model ROC-AUC comparison",
        "source": "reports/t10_exright_model_results.csv",
        "status": "OK",
    },
    {
        "name": "table_horizon_comparison.csv",
        "asset_type": "table",
        "chapter": "Chapter 6",
        "description": "Existing short-term versus T+10 horizon comparison",
        "source": "reports/t10_vs_existing_horizon_comparison.csv",
        "status": "OK",
    },
    {
        "name": "chart_horizon_comparison_accuracy.png",
        "asset_type": "chart",
        "chapter": "Chapter 6",
        "description": "Short-term versus T+10 accuracy comparison",
        "source": "reports/t10_vs_existing_horizon_comparison.csv",
        "status": "OK",
    },
    {
        "name": "final_update_summary_for_latex.md",
        "asset_type": "notes",
        "chapter": "Chapter 5/6/7",
        "description": "Final baseline and T+10 update summary for LaTeX editing",
        "source": "new final experiment outputs",
        "status": "OK",
    },
    {
        "name": "latex_update_instructions.md",
        "asset_type": "notes",
        "chapter": "Chapter 5/6/7",
        "description": "Concrete LaTeX update instructions",
        "source": "new final experiment outputs",
        "status": "OK",
    },
    {
        "name": "citation_source_guide.md",
        "asset_type": "notes",
        "chapter": "Chapter 2/3/5/6",
        "description": "Citation search guide for event study, abnormal-return labeling, corporate actions, and tabular ML",
        "source": "methodology requirements and final experiment design",
        "status": "OK",
    },
    {
        "name": "table_t1_rights_issue_baseline_results.csv",
        "asset_type": "table",
        "chapter": "Chapter 6",
        "description": "T+1 rights-issue baselines on the original 91.7% XGBoost setup",
        "source": "reports/t1_rights_issue_baseline_results.csv",
        "status": "OK",
    },
    {
        "name": "chart_t1_rights_issue_accuracy.png",
        "asset_type": "chart",
        "chapter": "Chapter 6",
        "description": "T+1 rights-issue model accuracy",
        "source": "reports/t1_rights_issue_baseline_results.csv",
        "status": "OK",
    },
    {
        "name": "chart_t1_rights_issue_roc_auc.png",
        "asset_type": "chart",
        "chapter": "Chapter 6",
        "description": "T+1 rights-issue model ROC-AUC",
        "source": "reports/t1_rights_issue_baseline_results.csv",
        "status": "OK",
    },
    {
        "name": "table_t7_exright_model_results.csv",
        "asset_type": "table",
        "chapter": "Chapter 6",
        "description": "T+7 ex-right anchored four-model results",
        "source": "reports/t7_exright_model_results.csv",
        "status": "OK",
    },
    {
        "name": "chart_t7_exright_accuracy.png",
        "asset_type": "chart",
        "chapter": "Chapter 6",
        "description": "T+7 model accuracy",
        "source": "reports/t7_exright_model_results.csv",
        "status": "OK",
    },
    {
        "name": "chart_t7_exright_roc_auc.png",
        "asset_type": "chart",
        "chapter": "Chapter 6",
        "description": "T+7 model ROC-AUC",
        "source": "reports/t7_exright_model_results.csv",
        "status": "OK",
    },
    {
        "name": "table_t1_t7_model_comparison.csv",
        "asset_type": "table",
        "chapter": "Chapter 6",
        "description": "Combined T+1 rights-issue and T+7 model comparison",
        "source": "reports/t1_t7_model_comparison.csv",
        "status": "OK",
    },
    {
        "name": "t1_t7_experiment_summary_for_latex.md",
        "asset_type": "notes",
        "chapter": "Chapter 6/7",
        "description": "Interpretation and reporting cautions for T+1 and T+7 experiments",
        "source": "reports/t1_t7_experiment_summary.md",
        "status": "OK",
    },
]


def update_asset_index() -> None:
    """Append new assets to CSV and markdown index."""

    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = ASSET_DIR / "asset_index.csv"
    if csv_path.exists():
        index = pd.read_csv(csv_path)
    else:
        index = pd.DataFrame(columns=["name", "asset_type", "chapter", "description", "source", "status"])
    new = pd.DataFrame(NEW_ASSETS)
    merged = pd.concat([index[~index["name"].isin(new["name"])], new], ignore_index=True)
    merged.to_csv(csv_path, index=False)
    (ASSET_DIR / "asset_index.md").write_text(dataframe_to_markdown(merged), encoding="utf-8")


def write_final_update_summary() -> None:
    """Write final update summary for LaTeX."""

    baseline = pd.read_csv(REPORTS_DIR / "baseline_model_comparison.csv")
    subset = pd.read_csv(REPORTS_DIR / "baseline_subset_comparison.csv")
    t10 = pd.read_csv(REPORTS_DIR / "t10_exright_model_results.csv")
    t10_report = (REPORTS_DIR / "t10_exright_dataset_report.md").read_text(encoding="utf-8")
    horizon = pd.read_csv(REPORTS_DIR / "t10_vs_existing_horizon_comparison.csv")
    best_t10 = t10[t10["status"].eq("trained")].sort_values(["accuracy", "ROC-AUC"], ascending=False).iloc[0]
    lines = [
        "# Final Update Summary for LaTeX",
        "",
        "## Baselines Completed",
        "",
        "- Logistic Regression: completed.",
        "- Random Forest: completed.",
        "- LightGBM: completed.",
        "- XGBoost: retrained on the same 1682-sample dataset and split as the baseline models; also trained in the T+10 branch.",
        "",
        "## Baseline Versus XGBoost",
        "",
        dataframe_to_markdown(baseline),
        "",
        "Interpretation: the baseline table is included for fair comparison on the same final abnormal-return dataset. "
        "The result should be reported without claiming that XGBoost dominates every all-event baseline. "
        "The central thesis claim remains selective prediction: stronger performance appears after conditioning on event regimes.",
        "",
        "## Baseline Subset Comparison",
        "",
        dataframe_to_markdown(subset),
        "",
        "## T+10 Dataset",
        "",
        t10_report,
        "",
        "## Best T+10 Result",
        "",
        f"- subset: {best_t10['subset']}",
        f"- model: {best_t10['model']}",
        f"- samples: {best_t10['samples']}",
        f"- accuracy: {float(best_t10['accuracy']):.4f}",
        f"- F1: {float(best_t10['F1']):.4f}",
        f"- ROC-AUC: {float(best_t10['ROC-AUC']):.4f}",
        f"- threshold: {float(best_t10['best_threshold']):.2f}",
        "",
        "## T+10 Versus Existing Horizon",
        "",
        dataframe_to_markdown(horizon),
        "",
        "T+10 is an additional medium-term experiment. It does not replace the main selective short-term result. "
        "The strongest T+10 result appears in a smaller event-specific subset and should be interpreted as exploratory.",
        "",
        "## How to Report the Updated Baseline Result",
        "",
        "- In the fair all-event comparison, Logistic Regression has the highest accuracy/ROC-AUC among the four models.",
        "- XGBoost retrained on the same 1682 samples does not dominate the pooled all-event task.",
        "- This does not invalidate the XGBoost-based selective evaluation, because `final_evaluation_table.csv` reports event-regime-conditioned results.",
        "- State clearly that all-event directional prediction is noisy, while selective/event-regime prediction remains the main contribution.",
        "- Avoid saying `XGBoost is always best`; instead say `XGBoost remains the central nonlinear model for selective/event-specific experiments, while baseline comparison reveals that the pooled task is not model-dominated`.",
        "",
        "## Citation Work Needed",
        "",
        "- Use `reports/thesis_assets/citation_source_guide.md` to collect references for Chapter 2 and the methodology/evaluation sections.",
        "- Minimum required citation groups: event study methodology, abnormal return/CAR, corporate action price effects, Vietnamese market context, XGBoost/LightGBM/tabular ML, time-series evaluation, and LLM-assisted information extraction.",
        "- Prefer peer-reviewed papers and official market documentation; use blogs only for implementation notes, not thesis claims.",
        "",
        "## LaTeX TODOs",
        "",
        "- Replace Table 6.2 Baseline Model Comparison with `reports/thesis_assets/table_baseline_model_comparison.csv`.",
        "- Add subset baseline comparison using `reports/thesis_assets/table_baseline_subset_comparison.csv`.",
        "- Add a Chapter 6 subsection titled `Medium-Term Ex-Right Anchored T+10 Experiment`.",
        "- Add `reports/thesis_assets/table_t10_exright_model_results.csv` and `reports/thesis_assets/table_horizon_comparison.csv`.",
        "- Mention in Chapter 7 that T+10 is a useful extension but not the primary selected signal.",
    ]
    (ASSET_DIR / "final_update_summary_for_latex.md").write_text("\n".join(lines), encoding="utf-8")


def write_latex_instructions() -> None:
    """Write concrete LaTeX update instructions."""

    lines = [
        "# LaTeX Update Instructions",
        "",
        "Do not rewrite the whole thesis. Update only the sections that still contain baseline/T+10 TODOs.",
        "",
        "## Files to edit",
        "",
        "- `chapters/chapter5_experimental_setup.tex` or the corresponding Chapter 5 file in `thesis_report/`.",
        "- `chapters/chapter6_results_and_discussion.tex` or the corresponding Chapter 6 file in `thesis_report/`.",
        "- `chapters/chapter7_conclusion.tex` only if the T+10 result is discussed in future work or limitations.",
        "",
        "## Replace TODO baseline table",
        "",
        "- Use `reports/thesis_assets/table_baseline_model_comparison.csv`.",
        "- Include `reports/thesis_assets/chart_baseline_model_comparison_accuracy.png`.",
        "- Include `reports/thesis_assets/chart_baseline_model_comparison_roc_auc.png` if ROC-AUC comparison is discussed.",
        "- Important: this table now retrains XGBoost on the same 1682-sample dataset and `time_split_adjusted_event_date` split as Logistic Regression, Random Forest, and LightGBM.",
        "- Interpretation to write: Logistic Regression performs best in the fair pooled all-event baseline, while XGBoost is not dominant on the noisy pooled task.",
        "- Do not remove the selective XGBoost result; explain it separately as event-regime-conditioned evaluation.",
        "",
        "## Add subset baseline comparison",
        "",
        "- Use `reports/thesis_assets/table_baseline_subset_comparison.csv`.",
        "- Figure: `reports/thesis_assets/chart_baseline_subset_accuracy.png`.",
        "- State that subset-level comparisons are exploratory and sample-size dependent.",
        "",
        "## Add Medium-Term Ex-Right Anchored T+10 Experiment",
        "",
        "- Suggested title: `Medium-Term Ex-Right Anchored T+10 Experiment`.",
        "- Dataset table: `reports/thesis_assets/table_t10_exright_model_results.csv`.",
        "- Figures: `chart_t10_exright_accuracy.png`, `chart_t10_exright_roc_auc.png`.",
        "- Horizon comparison: `reports/thesis_assets/table_horizon_comparison.csv` and `chart_horizon_comparison_accuracy.png`.",
        "",
        "## Interpretation constraints",
        "",
        "- Do not claim that T+10 universally improves performance.",
        "- Do not claim that every event can be predicted reliably.",
        "- Do not claim that retrained XGBoost is the best model in the all-event baseline table.",
        "- Keep the main claim as selective prediction: strong signal is concentrated in specific event regimes.",
        "- Mention that T+10 is a lecturer-suggested robustness/extension experiment anchored at the first validated ex-right trading date.",
        "",
        "## Citation update checklist",
        "",
        "- Add a short literature paragraph before the baseline table explaining why tree-based and linear baselines are compared on tabular financial event features.",
        "- Add citations for event-study methodology and abnormal-return labeling in Chapter 2 or Chapter 3.",
        "- Add citations for corporate action/ex-dividend reaction studies before discussing ex-right anchored labels.",
        "- Add citations for XGBoost and LightGBM in the model setup section.",
        "- Add citations for time-based splitting or walk-forward validation when discussing train/test design.",
        "- Use `reports/thesis_assets/citation_source_guide.md` for concrete search queries and source selection rules.",
        "",
        "## Add T+1 Rights-Issue Baseline Replication",
        "",
        "- Use `reports/thesis_assets/table_t1_rights_issue_baseline_results.csv`.",
        "- Figures: `chart_t1_rights_issue_accuracy.png` and `chart_t1_rights_issue_roc_auc.png`.",
        "- State that the setup contains 116 binary samples and uses stratified random 80/20 because the original time-split minimum was not met.",
        "- State that LightGBM and the existing XGBoost result both reach 91.7% accuracy, but the test set has only 24 rows.",
        "",
        "## Add T+7 Experiment",
        "",
        "- Use `reports/thesis_assets/table_t7_exright_model_results.csv`.",
        "- Figures: `chart_t7_exright_accuracy.png` and `chart_t7_exright_roc_auc.png`.",
        "- Use `reports/thesis_assets/t1_t7_experiment_summary_for_latex.md` for interpretation.",
        "- Separate time-split all-event results from random-split subset results.",
        "- Do not report the best 96.2% subset result without its subset name, coverage, 52-row test set, split type, and threshold-optimization caveat.",
    ]
    (ASSET_DIR / "latex_update_instructions.md").write_text("\n".join(lines), encoding="utf-8")


def write_citation_source_guide() -> None:
    """Write a guide for finding thesis citations."""

    lines = [
        "# Citation Source Guide",
        "",
        "This guide lists the citation areas needed for the final thesis update. It is a search guide, not a bibliography. Verify every source manually before adding it to BibTeX.",
        "",
        "## Source quality order",
        "",
        "1. Peer-reviewed journal articles and conference papers.",
        "2. Working papers from SSRN, arXiv, NBER, universities, or recognized research institutes, when peer-reviewed sources are limited.",
        "3. Official documentation from exchanges, regulators, depositories, and data providers.",
        "4. Technical documentation for libraries and models, such as XGBoost, LightGBM, scikit-learn, vnstock, or Ollama/Gemma runtime notes.",
        "5. News or blog posts only for implementation context; do not use them as primary evidence for research claims.",
        "",
        "## Core citation themes and search queries",
        "",
        "### Event study and abnormal returns",
        "",
        "Use these for Chapter 2 methodology and Chapter 3 labeling design.",
        "",
        "- `event study methodology abnormal returns stock market`",
        "- `cumulative abnormal return event study methodology`",
        "- `market model event study abnormal return finance`",
        "- `short window event study stock price reaction`",
        "- `event study emerging markets abnormal returns`",
        "",
        "What to cite: a foundational event-study method paper, one modern survey or textbook-style reference, and one applied finance paper using abnormal returns around corporate announcements.",
        "",
        "### Corporate actions and ex-dividend/ex-right dates",
        "",
        "Use these around the event-window construction and T+10 ex-right anchored experiment.",
        "",
        "- `ex dividend date price reaction stock market`",
        "- `cash dividend announcement ex dividend date abnormal return`",
        "- `stock dividend rights issue price reaction event study`",
        "- `rights issue announcement abnormal return emerging market`",
        "- `corporate actions ex-right date price adjustment`",
        "",
        "What to cite: studies on cash dividends, stock dividends, rights issues, and ex-dividend or ex-right price behavior. If Vietnamese-market papers are scarce, cite broader emerging-market evidence and state the limitation.",
        "",
        "### Vietnamese stock market context",
        "",
        "Use these to justify the data setting and market-specific limitations.",
        "",
        "- `Vietnam stock market dividend event study`",
        "- `Vietnamese stock market corporate announcements abnormal returns`",
        "- `HOSE HNX UPCOM market microstructure Vietnam`",
        "- `Vietnam stock market efficiency event study`",
        "- `Vietnam corporate action dividend rights issue stock price reaction`",
        "",
        "Also collect official references for terminology and data fields from HOSE, HNX, VSDC, SSC, and exchange/depository documentation. Use official sources for definitions such as ex-right date, record date, payment date, and corporate action processing.",
        "",
        "### Machine learning for tabular financial prediction",
        "",
        "Use these in Chapter 5 model setup and Chapter 6 discussion.",
        "",
        "- `XGBoost tabular data classification financial prediction`",
        "- `LightGBM gradient boosting decision trees tabular data`",
        "- `random forest logistic regression baseline financial prediction`",
        "- `machine learning stock return prediction tabular features`",
        "- `gradient boosting stock return prediction event features`",
        "",
        "What to cite: the original XGBoost paper, the LightGBM paper, and one or two applied financial prediction papers using tree-based tabular models. The baseline section should cite why Logistic Regression and Random Forest are standard comparators.",
        "",
        "### Time split and leakage prevention",
        "",
        "Use these where the thesis explains train/test design.",
        "",
        "- `time series cross validation financial machine learning leakage`",
        "- `look-ahead bias financial machine learning train test split`",
        "- `purged cross validation financial machine learning`",
        "- `walk forward validation stock prediction`",
        "",
        "What to cite: sources on look-ahead bias and time-aware validation. Explain that future close/return/label columns are excluded from feature inputs.",
        "",
        "### LLM-assisted information extraction",
        "",
        "Use these in the extraction methodology, not in the prediction section.",
        "",
        "- `large language models information extraction financial news structured events`",
        "- `LLM assisted information extraction financial text`",
        "- `financial event extraction from news text`",
        "- `rule based and LLM information extraction hybrid pipeline`",
        "",
        "What to cite: financial event extraction or information extraction papers. Make clear that the LLM is not a price predictor in this thesis; it only helps convert unstructured text to structured event fields.",
        "",
        "## Suggested placement in LaTeX",
        "",
        "- Chapter 2: event study, abnormal returns, corporate actions, Vietnamese market context, ML baselines.",
        "- Chapter 3: event extraction schema, LLM-assisted extraction, leakage-safe dataset construction.",
        "- Chapter 5: baseline model setup, XGBoost/LightGBM details, time split, evaluation metrics.",
        "- Chapter 6: selective prediction interpretation, T+10 ex-right experiment, limitations of all-event prediction.",
        "- Chapter 7: limitations and future work such as sector-aware modeling and out-of-time validation.",
        "",
        "## Citation cautions",
        "",
        "- Do not cite CafeF news articles as academic evidence; use them only as data source examples if needed.",
        "- Do not cite vnstock/CafeF fallback as proof of market behavior; cite them only for data collection/tooling if documented.",
        "- Do not use sources from the archived/mock/synthetic phase to support final claims.",
        "- Do not overclaim 75 percent accuracy. Cite selective prediction and report coverage with any high-accuracy subset.",
    ]
    (ASSET_DIR / "citation_source_guide.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Update final thesis assets."""

    update_asset_index()
    write_final_update_summary()
    write_latex_instructions()
    write_citation_source_guide()
    print("updated_assets=asset_index.md,final_update_summary_for_latex.md,latex_update_instructions.md,citation_source_guide.md")


if __name__ == "__main__":
    main()
