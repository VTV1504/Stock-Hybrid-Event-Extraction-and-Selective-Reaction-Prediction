# Final submission checklist, round 2

## Current files

- Main canonical source/PDF: `../paper_ieee/event_stock_reaction_ieee.tex` / `.pdf`.
- Identical named submission PDF: `paper_camera_ready_v2.pdf`.
- Separate supplement: `../paper_ieee/supplementary_material.pdf` (do not append to the main six-page file).
- Source package: `ieee_camera_ready_v2_source.zip`; hashes and QA: `v2/release_manifest.json`, `v2/verification.json`, `audit/build_qa.json`.
- Current response matrix: `reviewer_response_matrix.md`. Older round-1 reports remain historical evidence, not a claim that all round-2 tasks are resolved.

## Local checks completed

- Fresh pdflatex/BibTeX build: main **6 pages**, supplement **2 pages**; English, IEEEtran conference layout, A4, two columns.
- All fonts embedded, no Type 3 fonts, PDF 1.6, searchable text, no encryption, verified title/author metadata.
- No missing glyphs, undefined citations, unresolved cross-references, overfull boxes or manuscript placeholders.
- Figures 1-4, Tables I-IV, author block, equations and bibliography inspected in rendered pages. Enlarged vector envelope is directly after Dung T. Cao in both PDFs.
- Three nonfatal underfull-box notices remain in the main build (one horizontal, two vertical). They concern line/float spacing, not clipped or overlapping text; all six pages were visually checked. The references-heavy final page is not filled with additional unsupported material. The supplement has no underfull notices.
- Table I caption is exactly "Frozen out-of-time confirmatory results." The benchmark is explicitly "used as a market proxy".
- 280 printed numeric cells/CI endpoints checked against artifacts; 330 frozen prediction metric checks and source/target hash/arithmetic checks pass.
- Accepted and round-1 snapshots preserved; controlling data/configuration/models/results unchanged. New analyses have a frozen plan and explicit retrospective status.
- Abstract, Introduction, Discussion and Conclusion do not claim stable universal prediction, LLM uplift, investment profitability or independent validation of post-hoc T+7. AI Use Declaration and verified bibliography are retained.

## Scientific items not completed

- Publication dates have been traced and filtered retrospectively, but first-publication/update semantics are not verified. Original model training still includes possibly ineligible rows. Do not describe the sensitivity as a leakage repair or deployable evaluation.
- The three-arm LLM extraction pilot is incomplete after a predefined timeout guard. No comparative extraction accuracy or downstream uplift can be reported.
- No completed independent human gold annotations exist; the new 55-article packet is blank.
- No verified VN-Index/adjustment pair is available for alternate-benchmark metrics.
- Semantic duplicates versus distinct components still need independent source adjudication. Zero literal duplicates does not settle that question.
- Economic execution/cost backtesting remains future work.

## Researcher confirmation before submission

1. Reconcile author names/order with EDAS. The supplied PDF order is preserved; reviewer notes identify a discrepancy in public registration. Confirm Dung T. Cao as corresponding author and supply an email only if verified and required.
2. Check the current RIVF author kit and accepted-paper instructions, including copyright/footer rules and whether a corresponding-author symbol and separate supplement are permitted. The official [RIVF CFP](https://rivf2026.org/call-for-papers.html) specifies the IEEE A4 six-page format; an acceptance-specific kit takes precedence.
3. Run the final PDF through the conference's IEEE PDF eXpress workflow and confirm certification. Local font/layout checks are **not** PDF eXpress certification. No ID, approval, copyright line or upload was invented.
4. Approve the explicit information-availability and incomplete-ablation disclosures and the AI Use Declaration. Do not remove the residual limitations while retaining the exploratory figures.
5. Decide whether to fund a separately planned complete extraction experiment and arrange two independent annotators plus adjudication; neither can be replaced with generated labels.
6. Confirm submission/copyright rights for any released source articles and data. The source ZIP is a LaTeX/build-source package, not permission to redistribute cached third-party news or prices.

No conference submission or third-party upload has been performed.
