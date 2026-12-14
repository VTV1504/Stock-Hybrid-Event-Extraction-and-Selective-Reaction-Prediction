# Final Paper Revision Bundle

This directory is the authoritative paper-editing bundle for the revised
T+1, T+3, T+7, and T+10 experiments. It contains no T+5 result table or T+5
figure. The immutable original experiment remains elsewhere in the repository
for auditability.

Start with `revised_paper_draft.md` for the full manuscript draft, then use
`paper_results.md` and `paper_table_compact.csv` to verify the reporting tables. Use
`model_metrics.csv` for the complete model table, `confidence_intervals.csv`
for clustered uncertainty, and `selective_metrics.csv` plus
`risk_coverage.csv` for abstention analysis.

Evidence status must be preserved in the paper:

- T+3 and T+10: confirmatory revision-v1 results.
- T+1 learned models: protocol-blocked because calibration partitions are
  single-class; only the majority baseline is descriptive.
- T+7: supplementary post-hoc horizon amendment using the same frozen
  leakage-controlled methodology.

Do not combine this bundle with legacy random-split, test-selected subgroup,
T+5, or earlier 75%-97% claims. LightGBM is not part of the revised baseline
family and is not included.
