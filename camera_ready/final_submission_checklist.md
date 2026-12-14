# Final submission checklist

Status: locally built and audited; author/organizer confirmation still required. This is not IEEE PDF eXpress approval or a submission receipt.

## Completed

- [x] Working branch `rivf2026-camera-ready`; original IEEE source/PDF and ancillary files preserved in `accepted_snapshot/`.
- [x] Final changes synchronized to `paper_ieee/event_stock_reaction_ieee.tex` and `.pdf`, plus bibliography, figures and supplementary material, as subsequently requested.
- [x] Controlling dataset, real prices and configuration match the frozen manifest hashes. No original research data/model/results changed.
- [x] All 330 saved-prediction metric checks and 250 printed table/CI checks pass.
- [x] T+3 modest effects, weak T+5/T+10, T+1 calibration block, unstable abstention and rolling-origin shift retained.
- [x] T+7 explicitly post-hoc in the supplement; main text limited to one sentence.
- [x] LLM contribution, human gold, benchmark, deduplication and source-availability limitations are explicit rather than filled with invented evidence.
- [x] Only Dung T. Cao has the envelope icon. Vinh T. Vo does not. Author block and PDF metadata retain the supplied main-manuscript order.
- [x] English IEEE conference format, A4, main PDF 6 pages, separate supplementary PDF 2 pages, PDF version 1.6.
- [x] Clean build from a fresh directory, BibTeX and repeated LaTeX passes; no unresolved citations/references, missing characters or overfull boxes.
- [x] All fonts embedded; no Type 3 fonts, encryption or active URL annotations. Text is extractable/searchable.
- [x] Main pages 1-6 and supplementary pages 1-2 visually inspected; envelope, tables, axes, captions and reference columns checked. Grayscale plot differentiation checked using markers and line styles.
- [x] No TODO, TBD, placeholder or unresolved citation marker in final PDF text.
- [x] References checked against publisher/proceedings/original-paper records; author-name corrections documented.

## Author / organizer actions before upload

- [ ] Confirm the archived local manuscript is the exact accepted EDAS version, or provide the authoritative upload for a final comparison.
- [ ] Reconcile EDAS author names/order with the PDF: supplied manuscript says `Dung T. Cao and Vinh T. Vo`, public listing uses `Vo Thanh Vinh and Assoc. Prof Tuan-Dung Cao`. No automatic reversal was performed.
- [ ] Confirm corresponding-author spelling, affiliation and email if required. No email was inferred or added.
- [ ] Approve the newly explicit scientific caveats, especially rule-derived provenance and 70 late-publication observations, including 11 in the T+3 final test.
- [ ] Obtain the venue-specific camera-ready/PDF eXpress conference ID and any required copyright footer from the acceptance notice or organizer. Public generic IEEE guidance is not a venue-specific certificate.
- [ ] Run the final main PDF through the required official checker, if provided, and retain its approval. Do not append the two-page supplement to the six-page main PDF.
- [ ] Confirm supplementary upload is allowed, the paper-specific deadline, registration and copyright requirements. The public 25 November 2026 date is tentative.
- [ ] Submit through the official channel and retain the receipt. No upload or external communication was performed here.

## Research work not completed by this handoff

- [ ] Independently annotate and adjudicate the pilot before reporting any extraction precision, recall or F1.
- [ ] Complete a matched rule-only/LLM-only/hybrid experiment with verified model/prompt provenance if an incremental LLM claim is desired.
- [ ] Acquire a verified alternative benchmark and raw/adjusted conventions before claiming benchmark robustness.
- [ ] Prespecify semantic identity and publication-time eligibility, then use a new locked out-of-time period for stronger generalization claims.

These scientific gaps are disclosed in the submitted text; they are not marked complete merely because the local PDF compiles.
