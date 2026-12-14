# RIVF 2026 camera-ready handoff

Date: 2026-11-12. Branch: `rivf2026-camera-ready`.

## Final manuscript

As explicitly requested by the author, the canonical deliverables are now:

- `../paper_ieee/event_stock_reaction_ieee.tex`
- `../paper_ieee/event_stock_reaction_ieee.pdf` (6 A4 pages)
- `../paper_ieee/references.bib`
- `../paper_ieee/figures/` (vector PDF plots used by the paper)
- `../paper_ieee/supplementary_material.tex` and `.pdf` (2 A4 pages)

These are synchronized with `paper_camera_ready.tex/pdf` and the associated files in this folder. `audit/paper_ieee_sync_manifest.json` verifies the copies by SHA-256. All 43 inventoried pre-edit IEEE files remain in `accepted_snapshot/`. Use the canonical PDF above, not historical preview PNGs or the accepted snapshot, for review/submission.

`ieee_camera_ready_source.zip` contains the canonical `.tex`, `.bib`, compiled bibliography, three required vector plots and build readme. It was extracted into a fresh directory and compiled successfully using the canonical `event_stock_reaction_ieee` filename. It deliberately excludes reviewer attachments, raw articles, research data and archived outputs.

The main six-page limit excludes the separate supplement. Whether a supplement can be uploaded must be confirmed with the conference; it is not appended to the main paper PDF.

## Build

The source requires a standard TeX distribution with IEEEtran, BibTeX, amsmath/amssymb, booktabs, cite, graphicx, TikZ, url and balance (supplement only). No proprietary fonts, downloaded illustration or machine-learning model is required to compile. All result figures are included.

From `paper_ieee/`:

```text
pdflatex -interaction=nonstopmode -halt-on-error event_stock_reaction_ieee.tex
bibtex event_stock_reaction_ieee
pdflatex -interaction=nonstopmode -halt-on-error event_stock_reaction_ieee.tex
pdflatex -interaction=nonstopmode -halt-on-error event_stock_reaction_ieee.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary_material.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary_material.tex
```

For an isolated clean build with local checks and previews, run from the repository root:

```text
python camera_ready/scripts/build_camera_ready.py
python camera_ready/scripts/sync_paper_ieee.py
```

The helper uses `pdflatex`, `bibtex`, `pdfinfo`, `pdffonts`, `pdftotext` and `pdftoppm` on PATH. Each run creates a new `build/clean-*` directory rather than deleting previous evidence. `audit/build_qa.json` identifies the latest build and records page, font, text and reference checks. Figure regeneration is optional and reads existing frozen artifacts only: `python camera_ready/generate_paper_figures.py`.

## Evidence and response files

Start with `reviewer_response_matrix.md`, `experimental_audit.md` and `camera_ready_changelog.md`. Reviewer-specific details are in `ablation_report.md`, `benchmark_sensitivity_report.md`, `tplus1_diagnostics.md` and `deduplication_audit.md`. `annotation_protocol.md`, `annotation_articles.csv` and the empty `annotation_template.csv` support a future independent gold annotation; they are not an extraction-accuracy result.

Verification commands, not model-training commands:

```text
python camera_ready/scripts/audit_camera_ready.py
python camera_ready/scripts/verify_printed_results.py
```

`scripts/replay_rule_only.py` already ran once and produced the archived retrospective diagnostic in `audit/rule_only_replay/`. It need not be rerun to build or submit. Rerunning it would replace its timing measurements and require updating the reported machine-specific durations. It is not a matched three-arm ablation.

## Before submission

Follow `final_submission_checklist.md`. Author/EDAS reconciliation, any corresponding email, conference-specific PDF eXpress instructions, copyright and registration remain author actions. No PDF has been submitted or certified by PDF eXpress. Gold labels, a matched LLM ablation, alternative benchmark sensitivity and prospective publication-time eligibility remain scientific limitations, not completed experiments.
