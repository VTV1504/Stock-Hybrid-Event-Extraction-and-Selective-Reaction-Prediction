# Research artifact guide

This guide identifies the evidence supporting the current IEEE paper. Paths are relative to the project root. The data period is 1 January 2020 through 20 May 2026.

## Current paper and overview

Read `docs/event_stock_reaction_ieee_summary.md` and `paper_ieee/event_stock_reaction_ieee.pdf`. The latter is the canonical six-page paper, including the page-5 gutter repair. Its `.tex`, `references.bib`, original figure PDFs and separate `supplementary_material.pdf` are supplied. PDFs under `camera_ready/` and thesis submission folders preserve earlier versions.

## Controlling empirical evidence

The controlling experiment is `reports/experiments/revision-v1-clean-20260826-r2/`. `manifest.json` identifies input hashes, the feature list and configuration. Individual prediction files, calibration diagnostics, risk-coverage files and confidence intervals remain unchanged.

Use the separate corrected training-majority rows from `reports/results/baseline/revision-v1-clean-20260826-r2_majority_correction.csv` for paper-facing baseline comparisons. Older experiment-level majority rows reflect the earlier calibrated-baseline implementation and must not supersede this correction. `camera_ready/scripts/verify_printed_results.py` documents how printed table values were matched to their controlling sources.

`configs/revision_evaluation.json` fixes the original T+1/T+3/T+5/T+10 design. T+7 is post-hoc and has its own configuration and experiment, `revision-v1-1-posthoc-t7-20260827`. Historical protocol prose, paper drafts and thesis tables may describe a different paper-facing horizon set; the current IEEE manuscript and frozen experiment/configuration take precedence.

## Inputs and provenance

- `data/raw/cafef_articles.jsonl`: cached news; no collection is required to inspect it.
- `data/raw/price_data_real.csv`: frozen real OHLCV, not a mock fallback.
- `data/processed/extracted_events_validated_recovered.csv`: recovered structured events with audit fields.
- `data/processed/event_windows.csv`: ticker-specific trading windows.
- `data/processed/ml_dataset_abnormal_full.csv`: the 2,470-row controlling modeling export; horizon-specific neutral filtering occurs inside the protocol.
- `reports/experiments/revision-v1-clean-20260826-r2/manifest.json`: authoritative dataset/configuration hashes and feature policy.

`models/` contains historical fitted baselines and other model exports. The controlling prediction CSVs establish the paper's reported metrics; a model file must be matched to its own experiment/configuration rather than assumed to reproduce a reported number from its filename alone.

## Scientific qualifications

`camera_ready/publication_time_audit.md` and `camera_ready/v2/publication_time_sensitivity.csv` document retrospective date-proxy restrictions. These rescore frozen predictions without refitting and do not repair potential training contamination. `gold_standard_status.md` and `ablation_report_v2.md` identify absent human gold labels and an incomplete, resource-limited Gemma pilot. `benchmark_sensitivity_v2.md` documents the unverified alternative-index/adjustment comparison; `deduplication_sensitivity.md` distinguishes literal exact-record checks from unadjudicated semantic identity.

The eight reviewer issues and residual statuses are in `camera_ready/reviewer_response_matrix.md`. Accepted and round-1 manuscript snapshots are preserved. The scientific limitations apply even when all local numeric and layout checks pass.

## Legacy research and thesis assets

The earlier multi-model horizon/subset matrix, favorable random-split results, high-signal experiments, thesis text and presentation assets remain available for traceability. They are not interchangeable with confirmatory evidence in the revised paper. `archive/` contains legacy/mock/demo and superseded artifacts; do not use these to rebuild final labels.

In the GitHub handoff only, the original thesis submission directory is under `submission/DATN_VoThanhVinh_20226074/`. Source pipeline/data/report paths remain unchanged. The previous root README is preserved at `docs/legacy_pipeline_readme.md`; portions describe earlier mock/demo defaults and should be read historically. The handoff README and this guide provide the current entry points.

`release/file_manifest.csv` records original and repository paths, sizes and SHA-256 values for copied files. `release/excluded_files.csv` records excluded credentials, local environments, integration files and compilation intermediates. No original project file is deleted by the export.
