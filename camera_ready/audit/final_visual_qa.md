# Final visual and technical QA

Reviewed 2026-11-12. Clean-build record: `build_qa.json`, build directory `../build/clean-_7zl5ezc/`. Canonical manuscript files are synchronized by SHA-256 in `paper_ieee_sync_manifest.json`.

## Visual inspection

All six main-paper pages and both supplementary pages were rendered and inspected. Main page 1 has one vector envelope immediately after Dung T. Cao, none beside Vinh T. Vo, and the correct corresponding-author note. Page 2 has readable equation and indicator notation. Page 3 shows the rule-to-validation bypass above the optional Gemma box without overlap. Page 4 retains the confirmatory table and horizon/risk-coverage plots; axes, legends, star operating points and captions are within the page. Page 5 contains the rolling-origin plot and three smaller tables with increased numeric font size. Page 6 has complete references in two columns. The supplementary class-count and post-hoc tables are readable, and its final-page columns are balanced.

Grayscale page 4 was additionally rendered as `grayscale-4.png`. Models remain distinguishable by marker shape and solid/dashed/dotted lines, not color alone. Figure 1 also uses text labels and a dashed fallback, rather than relying exclusively on node color. There are no obscured labels, clipped chart axes, overlapping text or visibly missing glyphs in the inspected pages.

## Automated checks

- Main 6 pages, supplement 2 pages, A4 595.276 x 841.89 points, PDF 1.6.
- Fresh-directory pdflatex/BibTeX/repeated-pass build, not a stale auxiliary-file build.
- No overfull boxes, missing characters, undefined citations/references or unresolved rerun warnings in the final logs.
- Embedded Type 1/CID TrueType fonts; no Type 3 fonts.
- Searchable text, no encryption, no active URL annotations; bibliographic URLs remain readable text.
- PDF title and author metadata match the supplied main-manuscript title/order.
- No TODO/TBD/placeholder or `[?]` in extracted final PDF text.
- 250 printed numeric cells/CI endpoints verified against artifacts. A separate audit recomputes 330 prediction metrics and checks split/target arithmetic.

MiKTeX emits an environment log-file permission warning outside the workspace, but the actual compiler and inspection commands exit successfully. The retained logs contain benign underfull-box notices; these are not clipped text or unresolved citations. Local structural and visual checks are not IEEE PDF eXpress certification.

The final source archive includes only the active `.tex`, `.bib`, compiled `.bbl`, required vector figures and build readme. It excludes raw article text, empty annotation forms, review attachments, archived manuscripts, cached inference responses and research datasets.

The ZIP passed its CRC check and was independently extracted/compiled as `event_stock_reaction_ieee` in `../build/package-20261112-174409/`. That build also produced six A4 pages with no undefined references or overfull boxes; the supplement compiled as two pages. Generated bibliography line endings/trailing spaces were subsequently normalized without changing TeX tokens.
