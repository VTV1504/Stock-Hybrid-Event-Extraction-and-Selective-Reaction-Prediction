# Stock Hybrid Event Extraction & Selective Reaction Prediction

Research code, data, fitted models and reproducibility artifacts for **Hybrid Financial Event Extraction and Out-of-Time Prediction of Corporate-Action Price Reactions in Vietnam** (RIVF 2026).

The framework connects Vietnamese corporate-action news to ticker-specific price windows and chronological machine-learning evaluation. Rules extract events first; optional local Gemma assists incomplete extraction. Random Forest and XGBoost model market-adjusted reactions. Selective prediction is evaluated through coverage and risk, rather than assumed to improve performance.

Start with the [paper summary](docs/event_stock_reaction_ieee_summary.md), the [current IEEE paper](paper_ieee/event_stock_reaction_ieee.pdf), and the [evidence guide](docs/research_artifact_guide.md).

## Research status

The controlling experiment is `revision-v1-clean-20260826-r2`. Its data period is **1 January 2020 to 20 May 2026**. Training uses 2020-2023; the first half of 2024 fits sigmoid calibration, the second half selects policies, and the frozen final test covers 2025-20 May 2026. Outer boundaries use a maximum T+10 endpoint and a two-session embargo. Ticker identity and future-price/return/label columns are excluded from the 63 predictors.

At T+3, on 676 final observations:

| Model | Accuracy | Balanced accuracy | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training majority | 0.5828 | 0.5000 | 0.0000 | 0.5000 | 0.4172 |
| Random Forest | 0.5621 | 0.6067 | 0.6253 | 0.6277 | 0.4685 |
| XGBoost | 0.5459 | 0.5928 | 0.6167 | 0.6437 | 0.5024 |

The evidence indicates modest short-horizon discrimination. T+5 and T+10 are weak; learned T+1 models are blocked by a single-class calibration-fit partition. T+3 frozen confidence policies retain full coverage, so no abstention benefit is established at those operating points. T+7 is a separate post-hoc supplementary analysis. Earlier favorable random-split/subset results are historical exploration, not the main paper's confirmatory evidence.

All 7,035 exported events and 2,470 modeling rows have rule-based provenance. Incremental LLM extraction/prediction benefit is unproven. Article timing, semantic duplicates, missing human gold labels, benchmark composition and unknown price-adjustment conventions remain limitations. No investment-profitability claim is made.

## Repository layout

```text
src/                 Extraction, validation, prices, features, labels and evaluation
scripts/             Pipeline utilities and versioned experiment runners
configs/             Frozen revision protocol and post-hoc T+7 configuration
tests/               Regression checks for evaluation invariants
data/raw/            Cached articles and real OHLCV inputs
data/processed/      Validated/recovered events, windows and modeling datasets
models/              Saved model outputs and historical baseline artifacts
reports/experiments/ Frozen per-experiment manifests, predictions and diagnostics
reports/results/     Aggregated metrics, corrected majority baseline and analyses
camera_ready/        Audits, reviewer responses, accepted snapshots and revision evidence
paper_ieee/          Current manuscript, bibliography, original figures and layout audit
docs/                Paper summary, artifact guide, original pipeline documentation
thesis_report/       Thesis LaTeX and associated assets
submission/          Original thesis submission package, preserved separately
archive/             Legacy/demo/mock and superseded artifacts, not approved final evidence
release/             File checksums and export exclusions
```

Runtime environments, credentials, bytecode, editor/runtime integration files and reproducible TeX build intermediates are excluded. The original local project and its Git history are retained separately; this repository begins with a clean research snapshot. Research artifacts are copied byte-for-byte, with their hashes recorded in `release/file_manifest.csv`.

## Installation

Python 3.12 is the reference version used for this export. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to a local `.env` only if local inference is needed. Credentials and `.env` must remain untracked. Inspect saved CSV/JSON artifacts without running any collection or inference. The dependency list preserves the project's existing version ranges; it is not an exact historical environment lock. Serialized models should be used with compatible dependency versions.

## Reproduce checks without collection or training

```bash
python -B -m unittest discover -s tests -p "test_revision_protocol.py" -v
python -B scripts/verify_release_artifacts.py
```

`verify_release_artifacts.py` checks input hashes against the controlling manifest and checks that frozen future/ticker feature restrictions still hold. It does not fetch articles, invoke an LLM, collect prices or refit a model. The source hash manifest can also verify every copied research artifact.

The corrected majority definition used by the paper is in `reports/results/baseline/revision-v1-clean-20260826-r2_majority_correction.csv`; do not silently replace it with the older calibrated majority entries in the historical experiment CSV.

For a deliberately separate reproduction run, after reviewing the frozen configuration:

```bash
python scripts/run_revision_experiments.py --config configs/revision_evaluation.json --experiment-id reproduction-user-run
```

This is an explicit training command. Use a new experiment ID and keep the controlling outputs unchanged. Re-evaluation of the already observed final test is not new independent confirmation, and its results must not select thresholds, extraction policies or benchmarks.

## Manuscript

The canonical file is `paper_ieee/event_stock_reaction_ieee.pdf`, six A4 pages. `paper_ieee/supplementary_material.pdf` is separate. Compile the main source from its directory using pdflatex, BibTeX and two further pdflatex passes. Required figure PDFs and the generated `.bbl` are included. The existing figure assets and scientific text are preserved.

The latest local layout fix is documented in `paper_ieee/layout_audit/gutter_fix_report.txt`, with a measured page-5 gutter of approximately 0.15665 inch. Earlier `camera_ready` PDFs are historical snapshots. Local PDF checks are not IEEE PDF eXpress certification; this export does not claim official certification.

## Data and historical artifacts

The real research prices are `data/raw/price_data_real.csv`, containing 237,683 rows for 219 tickers. They originate from vnstock and CafeF fallback; provider rights and adjustment conventions must be assessed before redistribution or financial interpretation. Raw news, price data, manuscripts and thesis material retain their original third-party or author rights. This repository is private as requested.

The collection pipeline and its smoke mode remain available for development. Legacy mock data and older high-accuracy subset experiments are preserved for traceability under their original names/archives, but are not approved evidence for the revised paper. No collection, extraction, price rebuilding or training was performed while creating this repository snapshot.

The existing [Apache-2.0 license](LICENSE) is retained for applicable project code. It does not relicense third-party news, financial data or publication assets.
