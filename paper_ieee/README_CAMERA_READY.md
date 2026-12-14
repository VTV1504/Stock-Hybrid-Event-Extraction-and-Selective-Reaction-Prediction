# Final IEEE manuscript

Layout repair, 23 November 2026: the canonical PDF below now fixes the page-5 gutter using an unchanged Figure 4 with a 5.5bp placement adjustment. See `layout_audit/gutter_fix_report.txt` and `layout_audit/gutter_measurements.json`; measured gutter is 0.15665 inch. The earlier `camera_ready/paper_camera_ready_v2.pdf` and ZIP remain pre-repair historical snapshots, not the current submission files. Use `event_stock_reaction_ieee_pdfexpress_source.zip` for the current source-conversion bundle. IEEE PDF eXpress certification is still required externally.

The final camera-ready manuscript is `event_stock_reaction_ieee.tex` and its compiled `event_stock_reaction_ieee.pdf`: English, IEEE conference, A4, six pages. The separate `supplementary_material.pdf` is two pages and must not be appended to the main PDF under the six-page limit.

All round-2 scientific changes are included here. The accepted manuscript is preserved at `../camera_ready/accepted_snapshot/` and round 1 at `../camera_ready/round1_checkpoint/`. The round-2 snapshot is `../camera_ready/paper_camera_ready_v2.pdf`; the canonical PDF now additionally includes the layout-only repair described above. Use `../camera_ready/final_submission_checklist_v2.md` and `../camera_ready/reviewer_response_matrix.md` for scientific status, supplemented by the latest gutter report for submission/layout status.

Round 2 adds retrospective publication-date sensitivity without refitting or changing confirmatory results. The attempted matched extraction pilot is resource-limited, not a completed LLM-quality comparison. Gold annotations, a verified alternative benchmark and semantic event-identity adjudication remain unavailable. The new evidence and frozen plan are in `../camera_ready/v2/`; these are not an independent final test.

Build with a standard TeX distribution containing IEEEtran and the packages named in the preamble:

```text
pdflatex -interaction=nonstopmode -halt-on-error event_stock_reaction_ieee.tex
bibtex event_stock_reaction_ieee
pdflatex -interaction=nonstopmode -halt-on-error event_stock_reaction_ieee.tex
pdflatex -interaction=nonstopmode -halt-on-error event_stock_reaction_ieee.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary_material.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary_material.tex
```

The three vector PDF charts in `figures/` are required. The framework figure is drawn directly with TikZ. Compilation does not require data, models, inference, internet access or figure regeneration. `references.bib` is the bibliography source; `event_stock_reaction_ieee.bbl` is also supplied from the final build.

The envelope marks Dung T. Cao only. Author spelling/order must still be reconciled with EDAS, and any corresponding email must be supplied/verified by the authors. No email, copyright footer or PDF eXpress conference ID was invented. Local PDF checks passed, but no IEEE PDF eXpress certification or conference upload has been performed.

Historical `page-*.png` previews, auxiliary files and earlier build logs may remain in this working directory for preservation. They are not final outputs. Use the current PDF; authoritative clean-build evidence and page previews are under `../camera_ready/audit/` and `../camera_ready/build/`.
